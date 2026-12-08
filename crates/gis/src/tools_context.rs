//! `spatial.context_pack`: a compact spatial context ready for LLM analysis,
//! built from the summary plus optional nearby and intersection requests.

use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use geoagents_common::util::{arg_bool, arg_f64, arg_i64, as_i64, truthy};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult};
use serde_json::{json, Value};

use crate::support::{bbox_schema, py_str};
use crate::tools_intersects::SpatialIntersectsTool;
use crate::tools_nearby::SpatialNearbyTool;
use crate::tools_spatial::SpatialSummaryTool;

/// Sub-requests (nearby, intersections) attended per call.
const MAX_SUB_REQUESTS: usize = 10;

fn layer_count(layer: &Value) -> i64 {
    layer.get("count").and_then(as_i64).unwrap_or(0)
}

fn geom_types(layer: &Value) -> &[Value] {
    layer.get("geom_types").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])
}

fn field_str(value: &Value, key: &str) -> String {
    py_str(value.get(key).unwrap_or(&Value::Null))
}

/// Heuristic highlights of the summarized layers.
pub fn build_highlights(layers: &[Value]) -> Vec<String> {
    let non_empty: Vec<&Value> = layers.iter().filter(|l| layer_count(l) > 0).collect();
    if non_empty.is_empty() {
        return vec!["No se han encontrado elementos en las capas consultadas dentro del bbox.".to_string()];
    }

    let mut highlights =
        vec![format!("Se han detectado {} capas con elementos dentro del bbox.", non_empty.len())];

    // Most populated layer; the first one wins a tie.
    let mut top = non_empty[0];
    for layer in &non_empty[1..] {
        if layer_count(layer) > layer_count(top) {
            top = layer;
        }
    }
    highlights.push(format!(
        "La capa con mayor presencia es '{}' con {} elementos.",
        field_str(top, "name"),
        field_str(top, "count"),
    ));

    // Dominant geometry types.
    let geom_msgs = non_empty.iter().take(5).filter_map(|layer| {
        geom_types(layer).first().map(|dominant| {
            format!(
                "{}: predominan geometrías {} ({}).",
                field_str(layer, "name"),
                field_str(dominant, "geom_type"),
                field_str(dominant, "n"),
            )
        })
    });
    highlights.extend(geom_msgs.take(3));
    highlights
}

/// `dict(req)` with the defaults of a sub-request filled in.
fn sub_request(req: &Value, defaults: &[(&str, Value)]) -> Result<JsonMap> {
    let Value::Object(req) = req else {
        bail!("nearby/intersections requests must be objects");
    };
    let mut req_args = req.clone();
    for (key, value) in defaults {
        if !req_args.contains_key(*key) {
            req_args.insert(key.to_string(), value.clone());
        }
    }
    Ok(req_args)
}

fn sub_result(req_args: JsonMap, res: ToolResult) -> Value {
    json!({
        "request": req_args,
        "ok": res.ok,
        "data": if res.ok { res.data } else { json!({}) },
        "error": if res.ok { String::new() } else { res.error },
    })
}

fn requests<'a>(args: &'a JsonMap, key: &str) -> &'a [Value] {
    args.get(key).and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])
}

pub struct SpatialContextPackTool;

#[async_trait]
impl Tool for SpatialContextPackTool {
    fn name(&self) -> &'static str {
        "spatial.context_pack"
    }

    fn description(&self) -> &'static str {
        "Builds a compact spatial context pack ready for LLM analysis."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "bbox": bbox_schema(),
                "zoom": {"type": "integer"},
                "profile": {"type": "string"},
                "layers": {"type": "array"},
                "per_layer_limit": {"type": "integer"},
                "include_geom": {"type": "boolean"},
                "simplify_meters": {"type": "number"},
                "nearby": {"type": "array"},
                "intersections": {"type": "array"},
            },
            "required": ["bbox"],
        })
    }

    async fn invoke(&self, ctx: &Ctx, args: &JsonMap) -> Result<ToolResult> {
        let bbox = args.get("bbox").cloned().ok_or_else(|| anyhow!("'bbox'"))?;
        let zoom = args.get("zoom").cloned().unwrap_or(Value::Null);
        let mut profile = match args.get("profile").filter(|v| truthy(v)) {
            Some(value) => py_str(value).trim().to_lowercase(),
            None => "compact".to_string(),
        };
        if profile != "compact" && profile != "rich" {
            profile = "compact".to_string();
        }
        let rich = profile == "rich";

        let layers = args.get("layers").cloned().unwrap_or(Value::Null);
        let per_layer_limit = arg_i64(args, "per_layer_limit", if rich { 10 } else { 5 });
        let include_geom = arg_bool(args, "include_geom");
        let simplify_meters = arg_f64(args, "simplify_meters", 0.0);

        // 1) Base summary.
        let summary_args = json!({
            "bbox": bbox,
            "zoom": zoom,
            "layers": layers,
            "per_layer_limit": per_layer_limit,
            "random_sample": rich,
            "include_geom": rich && include_geom,
            "simplify_meters": simplify_meters,
        });
        let summary_res = SpatialSummaryTool
            .invoke(ctx, summary_args.as_object().expect("literal object"))
            .await?;
        if !summary_res.ok {
            return Ok(summary_res);
        }
        let summary = summary_res.data;

        // 2) Layers by relevance: more features first, then more geometry
        //    types. The sort is stable, as in Python.
        let mut layers_sorted: Vec<Value> =
            summary.get("layers").and_then(Value::as_array).cloned().unwrap_or_default();
        layers_sorted.sort_by(|a, b| {
            (layer_count(b), geom_types(b).len()).cmp(&(layer_count(a), geom_types(a).len()))
        });

        // 3) Compact samples for the LLM: the geometry only travels in the
        //    rich profile, when asked for.
        let compact_layers: Vec<Value> = layers_sorted
            .iter()
            .map(|layer| {
                let samples: Vec<Value> = layer
                    .get("samples")
                    .and_then(Value::as_array)
                    .map(Vec::as_slice)
                    .unwrap_or(&[])
                    .iter()
                    .map(|sample| {
                        let Some(sample) = sample.as_object() else { return sample.clone() };
                        let mut item: JsonMap = sample
                            .iter()
                            .filter(|(k, _)| k.as_str() != "geom_geojson")
                            .map(|(k, v)| (k.clone(), v.clone()))
                            .collect();
                        if rich && include_geom {
                            if let Some(geom) = sample.get("geom_geojson") {
                                item.insert("geom_geojson".to_string(), geom.clone());
                            }
                        }
                        Value::Object(item)
                    })
                    .collect();
                json!({
                    "name": layer.get("name").cloned().unwrap_or(Value::Null),
                    "table": layer.get("table").cloned().unwrap_or(Value::Null),
                    "count": layer.get("count").cloned().unwrap_or(json!(0)),
                    "geom_types": layer.get("geom_types").cloned().unwrap_or_else(|| json!([])),
                    "samples": samples,
                })
            })
            .collect();

        // 4) Heuristic highlights.
        let highlights = build_highlights(&compact_layers);

        let sub_include_geom = Value::Bool(rich && include_geom);

        // 5) Optional nearby requests.
        let mut nearby_results = Vec::new();
        for req in requests(args, "nearby").iter().take(MAX_SUB_REQUESTS) {
            let req_args = sub_request(
                req,
                &[
                    ("limit", json!(5)),
                    ("include_geom", sub_include_geom.clone()),
                    ("simplify_meters", json!(simplify_meters)),
                ],
            )?;
            let res = SpatialNearbyTool.invoke(ctx, &req_args).await?;
            nearby_results.push(sub_result(req_args, res));
        }

        // 6) Optional intersection requests.
        let mut intersections_results = Vec::new();
        for req in requests(args, "intersections").iter().take(MAX_SUB_REQUESTS) {
            let req_args = sub_request(
                req,
                &[
                    ("bbox", bbox.clone()),
                    ("limit", json!(5)),
                    ("include_geom", sub_include_geom.clone()),
                    ("simplify_meters", json!(simplify_meters)),
                ],
            )?;
            let res = SpatialIntersectsTool.invoke(ctx, &req_args).await?;
            intersections_results.push(sub_result(req_args, res));
        }

        // 7) Executive summary.
        let total_features: i64 = compact_layers.iter().map(layer_count).sum();
        let non_empty_layers = compact_layers.iter().filter(|l| layer_count(l) > 0).count();
        let top_layers: Vec<Value> = compact_layers
            .iter()
            .take(5)
            .map(|l| json!({"name": l["name"], "count": l["count"]}))
            .collect();

        Ok(ToolResult::ok(json!({
            "bbox": summary.get("bbox").cloned().unwrap_or(Value::Null),
            "zoom": summary.get("zoom").cloned().unwrap_or(Value::Null),
            "profile": profile,
            "executive_summary": {
                "total_layers_consulted": compact_layers.len(),
                "non_empty_layers": non_empty_layers,
                "total_features_detected": total_features,
                "top_layers": top_layers,
            },
            "highlights": highlights,
            "layers": compact_layers,
            "nearby": nearby_results,
            "intersections": intersections_results,
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn highlights_without_features() {
        let layers = vec![json!({"name": "a", "count": 0, "geom_types": []})];
        assert_eq!(
            build_highlights(&layers),
            vec!["No se han encontrado elementos en las capas consultadas dentro del bbox."]
        );
    }

    #[test]
    fn highlights_name_the_top_layer_and_dominant_types() {
        let layers = vec![
            json!({"name": "pts", "count": 7, "geom_types": [{"geom_type": "POINT", "n": 7}]}),
            json!({"name": "lines", "count": 7, "geom_types": [{"geom_type": "LINESTRING", "n": 6}]}),
            json!({"name": "empty", "count": 0, "geom_types": []}),
        ];
        assert_eq!(
            build_highlights(&layers),
            vec![
                "Se han detectado 2 capas con elementos dentro del bbox.",
                // A tie goes to the first layer.
                "La capa con mayor presencia es 'pts' con 7 elementos.",
                "pts: predominan geometrías POINT (7).",
                "lines: predominan geometrías LINESTRING (6).",
            ]
        );
    }
}
