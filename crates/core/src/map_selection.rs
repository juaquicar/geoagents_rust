//! Map selection of a run: which features to highlight and in which role.
//! Port of agents_core/map_selection.py.
//!
//! The LLM writes no SQL. The selection comes from the results of the tools
//! (layer + ids + role) and the query that returns the geometries is built
//! here, with identifiers of the catalog of the agent and the ids as
//! parameters.
//!
//! Shape stored in `output_json["map_selection"]`:
//!
//! ```json
//! {
//!   "layers":   [{"layer": "tramos", "role": "result", "ids": ["4", "9"]}],
//!   "features": [<support GeoJSON features: connection lines, origin points>],
//!   "truncated": false
//! }
//! ```
//!
//! Roles: `result` (what answers the question), `source` (where it starts
//! from), `neighbor` (the other side of a relation) and `connection` (line
//! between both).

use std::collections::{HashMap, HashSet};

use anyhow::Result;
use geoagents_common::gis::{geom_to_4326, get_layer_srid, quote_col, P};
use geoagents_common::models::{Agent, Run};
use geoagents_common::util::{as_f64, num, truthy};
use geoagents_common::{Ctx, JsonMap};
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{json, Value};

use crate::runner::py_str;

pub const MAX_IDS_PER_LAYER: usize = 500;
pub const MAX_EXTRA_FEATURES: usize = 200;

pub const ROLE_RESULT: &str = "result";
pub const ROLE_SOURCE: &str = "source";
pub const ROLE_NEIGHBOR: &str = "neighbor";
pub const ROLE_CONNECTION: &str = "connection";

static NULL: Value = Value::Null;
static STEP_REF_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\$step:([A-Za-z0-9_\-]+)").unwrap());

/// Painting order: the result goes last, to stay on top.
fn role_order(role: &str) -> u8 {
    match role {
        ROLE_NEIGHBOR => 1,
        ROLE_CONNECTION => 2,
        ROLE_RESULT => 3,
        _ => 0,
    }
}

fn get<'a>(value: &'a Value, key: &str) -> &'a Value {
    value.get(key).unwrap_or(&NULL)
}

fn catalog_by_name(catalog: &[Value]) -> HashMap<&str, &Value> {
    catalog
        .iter()
        .filter(|layer| layer.is_object())
        .filter_map(|layer| Some((layer.get("name")?.as_str()?, layer)))
        .collect()
}

// ── Extraction from the results of the tools ───────────────────────────────

fn id_col<'a>(catalog: &HashMap<&str, &'a Value>, layer_name: &Value) -> &'a str {
    layer_name
        .as_str()
        .and_then(|name| catalog.get(name))
        .and_then(|layer| layer.get("id_col")?.as_str())
        .filter(|col| !col.is_empty())
        .unwrap_or("id")
}

/// `[row[key] for row in rows if row[key] is not None]`.
fn values(rows: &Value, key: &str) -> Vec<Value> {
    rows.as_array()
        .map(|rows| {
            rows.iter()
                .filter_map(|row| row.as_object()?.get(key))
                .filter(|value| !value.is_null())
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

fn point_feature(point: &Value, role: &str) -> Option<Value> {
    let point = point.as_object()?;
    let lon = as_f64(point.get("lon")?)?;
    let lat = as_f64(point.get("lat")?)?;
    Some(json!({
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [num(lon), num(lat)]},
        "properties": {"_feature_type": role},
    }))
}

fn line_feature(lon1: &Value, lat1: &Value, lon2: &Value, lat2: &Value) -> Option<Value> {
    let coords = json!([
        [num(as_f64(lon1)?), num(as_f64(lat1)?)],
        [num(as_f64(lon2)?), num(as_f64(lat2)?)],
    ]);
    Some(json!({
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": coords},
        "properties": {"_feature_type": ROLE_CONNECTION},
    }))
}

/// `(layer, role, ids)`.
type Entry = (String, &'static str, Vec<Value>);

fn add(entries: &mut Vec<Entry>, layer: &Value, role: &'static str, ids: Vec<Value>) {
    if let Some(layer) = layer.as_str().filter(|name| !name.is_empty()) {
        if !ids.is_empty() {
            entries.push((layer.to_string(), role, ids));
        }
    }
}

fn id_list(value: &Value) -> Vec<Value> {
    value.as_array().cloned().unwrap_or_default()
}

/// Entries and support features for the result of a tool.
fn extract(tool: &str, data: &Value, catalog: &HashMap<&str, &Value>, entries: &mut Vec<Entry>, extras: &mut Vec<Value>) {
    match tool {
        "spatial.intersects" => {
            let items = get(data, "items");
            add(entries, get(data, "source_layer"), ROLE_RESULT, values(items, "source_id"));
            add(entries, get(data, "target_layer"), ROLE_NEIGHBOR, values(items, "target_id"));
        }
        "spatial.within_distance" => {
            add(entries, get(data, "source_layer"), ROLE_RESULT, values(get(data, "features"), "fid"));
        }
        "spatial.nearest_neighbor" => {
            let pairs = get(data, "pairs");
            add(entries, get(data, "source_layer"), ROLE_SOURCE, values(pairs, "src_fid"));
            add(entries, get(data, "neighbor_layer"), ROLE_NEIGHBOR, values(pairs, "nbr_fid"));
            for pair in pairs.as_array().into_iter().flatten().filter(|pair| pair.is_object()) {
                extras.extend(line_feature(
                    get(pair, "src_lon"),
                    get(pair, "src_lat"),
                    get(pair, "nbr_lon"),
                    get(pair, "nbr_lat"),
                ));
            }
        }
        "spatial.network_trace" | "spatial.route_cost" => {
            add(entries, get(data, "layer"), ROLE_RESULT, id_list(get(data, "segment_ids")));
            if truthy(get(data, "path_found")) {
                for key in ["start_point", "end_point"] {
                    extras.extend(point_feature(get(data, key), ROLE_SOURCE));
                }
            }
        }
        "spatial.network_service_area" => {
            add(entries, get(data, "layer"), ROLE_RESULT, id_list(get(data, "reachable_segment_ids")));
            let origin = get(data, "origin_point");
            let origin = if truthy(origin) { origin } else { get(data, "start_point") };
            extras.extend(point_feature(origin, ROLE_SOURCE));
        }
        "spatial.buffer" => {
            let target = get(data, "target_layer");
            add(entries, target, ROLE_RESULT, values(get(data, "items"), id_col(catalog, target)));
            let empty = json!({});
            let source = Some(get(data, "source")).filter(|s| s.is_object()).unwrap_or(&empty);
            if truthy(get(source, "layer")) && !get(source, "id").is_null() {
                add(entries, get(source, "layer"), ROLE_SOURCE, vec![get(source, "id").clone()]);
            } else {
                let point = get(source, "point");
                let point = if truthy(point) { point } else { source };
                extras.extend(point_feature(point, ROLE_SOURCE));
            }
        }
        "spatial.context_pack" => {
            for (key, sub_tool) in [("nearby", "spatial.nearby"), ("intersections", "spatial.intersects")] {
                for sub in get(data, key).as_array().into_iter().flatten() {
                    if sub.is_object() && truthy(get(sub, "ok")) && get(sub, "data").is_object() {
                        extract(sub_tool, get(sub, "data"), catalog, entries, extras);
                    }
                }
            }
        }
        _ if get(data, "items").is_array() => {
            // Tools that return rows of a layer with its original id column:
            // query_layer, nearby, centroid, count_within, spatial_join, clip...
            let layer = get(data, "layer");
            let layer = if truthy(layer) { layer } else { get(data, "source_layer") };
            add(entries, layer, ROLE_RESULT, values(get(data, "items"), id_col(catalog, layer)));
        }
        _ => {}
    }
}

/// Ids of the steps whose result another later step uses (intermediate steps).
fn consumed_step_ids(plan: &Value) -> HashSet<String> {
    let mut consumed = HashSet::new();
    for step in get(plan, "steps").as_array().into_iter().flatten().filter(|s| s.is_object()) {
        for dep in get(step, "depends_on").as_array().into_iter().flatten() {
            consumed.insert(py_str(dep));
        }
        let args = get(step, "args");
        let args = if truthy(args) { args.to_string() } else { "{}".to_string() };
        consumed.extend(STEP_REF_RE.captures_iter(&args).map(|c| c[1].to_string()));
    }
    consumed
}

/// Ids of a layer in a role, in order of appearance and without repeats.
struct Bucket {
    layer: String,
    role: &'static str,
    ids: Vec<String>,
    seen: HashSet<String>,
}

/// Builds the map selection from the executed steps.
///
/// Intermediate steps (their result feeds another step) go from `result` to
/// `source`: in "doorways near manhole 7", the manhole is the origin and the
/// doorways the result.
pub fn build_map_selection(executed_outputs: &[Value], catalog: &[Value], plan: Option<&Value>) -> Value {
    let by_name = catalog_by_name(catalog);
    let consumed = consumed_step_ids(plan.unwrap_or(&NULL));

    let mut merged: Vec<Bucket> = Vec::new();
    let mut extras: Vec<Value> = Vec::new();
    let mut truncated = false;

    for step in executed_outputs {
        if !step.is_object() || get(step, "type").as_str() != Some("tool") || !truthy(get(step, "ok")) {
            continue;
        }
        let data = get(step, "data");
        if !data.is_object() {
            continue;
        }
        let intermediate = consumed.contains(&py_str(get(step, "id")));
        let mut entries = Vec::new();
        extract(get(step, "name").as_str().unwrap_or(""), data, &by_name, &mut entries, &mut extras);
        for (layer, role, ids) in entries {
            if !by_name.contains_key(layer.as_str()) {
                continue;
            }
            let role = if intermediate && role == ROLE_RESULT { ROLE_SOURCE } else { role };
            let position = match merged.iter().position(|b| b.layer == layer && b.role == role) {
                Some(position) => position,
                None => {
                    merged.push(Bucket { layer, role, ids: Vec::new(), seen: HashSet::new() });
                    merged.len() - 1
                }
            };
            let bucket = &mut merged[position];
            for raw in ids {
                if raw.is_object() || raw.is_array() || raw.is_null() {
                    continue;
                }
                let id = py_str(&raw);
                if bucket.seen.insert(id.clone()) {
                    bucket.ids.push(id);
                }
            }
        }
    }

    // An id that already is a result is not repeated in another role in the same layer.
    let result_ids: HashMap<String, HashSet<String>> = merged
        .iter()
        .filter(|bucket| bucket.role == ROLE_RESULT)
        .map(|bucket| (bucket.layer.clone(), bucket.seen.clone()))
        .collect();
    for bucket in merged.iter_mut().filter(|bucket| bucket.role != ROLE_RESULT) {
        if let Some(results) = result_ids.get(&bucket.layer) {
            bucket.ids.retain(|id| !results.contains(id));
        }
    }

    merged.sort_by_key(|bucket| role_order(bucket.role));
    let mut layers = Vec::new();
    for mut bucket in merged {
        if bucket.ids.is_empty() {
            continue;
        }
        if bucket.ids.len() > MAX_IDS_PER_LAYER {
            bucket.ids.truncate(MAX_IDS_PER_LAYER);
            truncated = true;
        }
        layers.push(json!({"layer": bucket.layer, "role": bucket.role, "ids": bucket.ids}));
    }

    if extras.len() > MAX_EXTRA_FEATURES {
        extras.truncate(MAX_EXTRA_FEATURES);
        truncated = true;
    }

    json!({"layers": layers, "features": extras, "truncated": truncated})
}

/// Selection stored in the run or, in old runs, computed from its steps.
pub fn selection_for_run(run: &Run, agent: &Agent) -> Value {
    let output = &run.output_json;
    let stored = get(output, "map_selection");
    if stored.is_object() && get(stored, "layers").is_array() {
        return stored.clone();
    }
    let mut executed = get(output, "executed_outputs").as_array().cloned().unwrap_or_default();
    if executed.is_empty() && truthy(get(output, "tool")) && get(output, "data").is_object() {
        // Run of a direct tool (`tool_call`): its output is the result of the tool.
        executed = vec![json!({
            "id": "s1", "type": "tool", "name": get(output, "tool"),
            "ok": truthy(get(output, "ok")), "data": get(output, "data"),
        })];
    }
    build_map_selection(&executed, agent.layers(), output.get("plan"))
}

// ── From the selection to GeoJSON ──────────────────────────────────────────

async fn read_layer_rows(ctx: &Ctx, layer: &Value, ids: &[String], remaining: i64) -> Result<Vec<JsonMap>> {
    let geom = quote_col(get(layer, "geom_col").as_str().filter(|c| !c.is_empty()).unwrap_or("the_geom"));
    let id_col = quote_col(get(layer, "id_col").as_str().filter(|c| !c.is_empty()).unwrap_or("id"));
    let placeholders = vec!["%s"; ids.len()].join(", ");
    let sql = format!(
        "SELECT ST_AsGeoJSON({}) AS geom_geojson, {id_col} AS fid FROM {} \
         WHERE {id_col} IN ({placeholders}) AND {geom} IS NOT NULL LIMIT %s",
        geom_to_4326(&geom, get_layer_srid(layer)),
        ctx.qualified_table(layer),
    );
    let mut params: Vec<P> = ids.iter().map(P::from).collect();
    params.push(P::from(remaining));

    let mut conn = ctx.gis_readonly(&[layer]).await?;
    let rows = conn.fetch_all(&sql, &params).await;
    // Ends the read-only transaction also when the query failed.
    let finished = conn.finish().await;
    let rows = rows?;
    finished?;
    Ok(rows)
}

/// Reads from the GIS database the geometries of the selection and returns
/// `(features, truncated)`.
///
/// `ctx.agent` must be the agent of the run. Layers are looked up in the
/// CURRENT catalog: a layer removed since the run ran can no longer be read.
/// All the SQL comes from the catalog; the ids travel as text parameters and
/// PostgreSQL converts them to the type of the column, so it works the same
/// for integer, text or uuid ids and uses their index.
pub async fn selection_to_features(
    ctx: &Ctx,
    selection: &Value,
    catalog: &[Value],
    limit: i64,
) -> Result<(Vec<Value>, bool)> {
    let by_name = catalog_by_name(catalog);
    let mut features: Vec<Value> = Vec::new();
    let mut truncated = truthy(get(selection, "truncated"));

    for entry in get(selection, "layers").as_array().into_iter().flatten() {
        let remaining = limit - features.len() as i64;
        if remaining <= 0 {
            truncated = true;
            break;
        }
        let layer_name = get(entry, "layer");
        let layer = layer_name.as_str().and_then(|name| by_name.get(name)).copied();
        let ids: Vec<String> = get(entry, "ids")
            .as_array()
            .into_iter()
            .flatten()
            .filter(|id| !id.is_null())
            .map(py_str)
            .take(MAX_IDS_PER_LAYER)
            .collect();
        let Some(layer) = layer.filter(|layer| truthy(get(layer, "table"))) else { continue };
        if ids.is_empty() {
            continue;
        }
        if ids.len() as i64 > remaining {
            truncated = true;
        }

        let rows = match read_layer_rows(ctx, layer, &ids, remaining).await {
            Ok(rows) => rows,
            Err(err) => {
                tracing::error!("Could not read the selection of layer {}: {err:#}", py_str(layer_name));
                continue;
            }
        };

        let role = get(entry, "role");
        let role = if truthy(role) { role.clone() } else { json!(ROLE_RESULT) };
        for row in rows {
            let Some(geom_geojson) = row.get("geom_geojson").and_then(Value::as_str).filter(|g| !g.is_empty())
            else {
                continue;
            };
            let Ok(geometry) = serde_json::from_str::<Value>(geom_geojson) else { continue };
            let fid = match row.get("fid") {
                Some(fid @ (Value::String(_) | Value::Number(_) | Value::Bool(_))) => fid.clone(),
                Some(other) => json!(py_str(other)),
                None => json!("None"),
            };
            features.push(json!({
                "type": "Feature",
                "geometry": geometry,
                "properties": {"fid": fid, "layer": layer_name, "_feature_type": role},
            }));
        }
    }

    // Support features (lines and points) do not use up the quota of the query.
    let mut all: Vec<Value> =
        get(selection, "features").as_array().into_iter().flatten().filter(|f| f.is_object()).cloned().collect();
    all.extend(features);
    Ok((all, truncated))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn catalog() -> Vec<Value> {
        vec![
            json!({"name": "portales", "table": "msel_portales", "geom_col": "the_geom",
                   "id_col": "id", "geometry_kind": "point", "srid": 4326}),
            json!({"name": "tramos", "table": "msel_tramos", "geom_col": "geom",
                   "id_col": "gid", "geometry_kind": "line", "srid": 25830}),
            json!({"name": "arquetas", "table": "msel_arquetas", "geom_col": "the_geom",
                   "id_col": "uuid", "geometry_kind": "point", "srid": 4326}),
        ]
    }

    fn step(id: &str, name: &str, data: Value) -> Value {
        json!({"id": id, "type": "tool", "name": name, "ok": true, "data": data})
    }

    /// `{"layer/role": ids}`.
    fn by_layer(selection: &Value) -> Value {
        let mut out = serde_json::Map::new();
        for entry in selection["layers"].as_array().unwrap() {
            let key = format!("{}/{}", entry["layer"].as_str().unwrap(), entry["role"].as_str().unwrap());
            out.insert(key, entry["ids"].clone());
        }
        Value::Object(out)
    }

    #[test]
    fn items_use_the_layer_id_column() {
        let outputs = [step(
            "s1",
            "spatial.query_layer",
            json!({"layer": "tramos", "items": [{"gid": 4, "id": 999}, {"gid": 9}, {"otro": 1}]}),
        )];
        let selection = build_map_selection(&outputs, &catalog(), None);
        assert_eq!(by_layer(&selection), json!({"tramos/result": ["4", "9"]}));
        assert_eq!(selection["truncated"], false);
        assert_eq!(selection["features"], json!([]));
    }

    #[test]
    fn intermediate_step_becomes_source() {
        let plan = json!({"steps": [
            {"id": "s1", "type": "tool", "name": "spatial.query_layer", "args": {"layer": "arquetas"}},
            {"id": "s2", "type": "tool", "name": "spatial.nearby", "depends_on": ["s1"],
             "args": {"layer": "portales", "point": "$step:s1.data.items.0.centroid"}},
        ]});
        let outputs = [
            step("s1", "spatial.query_layer", json!({"layer": "arquetas", "items": [{"uuid": "a-1"}]})),
            step("s2", "spatial.nearby", json!({"layer": "portales", "items": [{"id": 1}, {"id": 2}]})),
        ];
        let selection = build_map_selection(&outputs, &catalog(), Some(&plan));
        assert_eq!(by_layer(&selection), json!({"arquetas/source": ["a-1"], "portales/result": ["1", "2"]}));
        // The result goes last, to be painted on top.
        assert_eq!(selection["layers"].as_array().unwrap().last().unwrap()["role"], "result");
    }

    #[test]
    fn reference_in_args_marks_step_as_intermediate_without_depends_on() {
        let plan = json!({"steps": [
            {"id": "s1", "type": "tool", "args": {}},
            {"id": "s2", "type": "tool", "args": {"source_id": "$step:s1.data.items.0.id"}},
        ]});
        let outputs = [step("s1", "spatial.query_layer", json!({"layer": "portales", "items": [{"id": 7}]}))];
        let selection = build_map_selection(&outputs, &catalog(), Some(&plan));
        assert_eq!(by_layer(&selection), json!({"portales/source": ["7"]}));
    }

    #[test]
    fn intersects_within_distance_and_buffer() {
        let outputs = [
            step("s1", "spatial.intersects", json!({
                "source_layer": "tramos", "target_layer": "portales",
                "items": [{"source_id": 1, "target_id": 10}, {"source_id": 1, "target_id": 11}],
            })),
            step("s2", "spatial.within_distance", json!({
                "source_layer": "arquetas", "features": [{"fid": "u-1"}, {"fid": "u-2"}],
            })),
            step("s3", "spatial.buffer", json!({
                "target_layer": "portales",
                "source": {"type": "layer_element", "layer": "arquetas", "id": "u-9"},
                "items": [{"id": 20}],
            })),
        ];
        let selection = by_layer(&build_map_selection(&outputs, &catalog(), None));
        assert_eq!(selection["tramos/result"], json!(["1"]));
        assert_eq!(selection["portales/neighbor"], json!(["10", "11"]));
        assert_eq!(selection["portales/result"], json!(["20"]));
        assert_eq!(selection["arquetas/result"], json!(["u-1", "u-2"]));
        assert_eq!(selection["arquetas/source"], json!(["u-9"]));
    }

    #[test]
    fn buffer_around_a_point_adds_the_origin() {
        let outputs = [step("s1", "spatial.buffer", json!({
            "target_layer": "portales", "source": {"point": {"lon": "-3.7", "lat": 40}},
            "items": [{"id": 20}],
        }))];
        let selection = build_map_selection(&outputs, &catalog(), None);
        assert_eq!(selection["features"][0]["geometry"], json!({"type": "Point", "coordinates": [-3.7, 40.0]}));
        assert_eq!(selection["features"][0]["properties"], json!({"_feature_type": "source"}));
    }

    #[test]
    fn nearest_neighbor_adds_connection_lines() {
        let outputs = [step("s1", "spatial.nearest_neighbor", json!({
            "source_layer": "portales", "neighbor_layer": "arquetas",
            "pairs": [{"src_fid": 1, "src_lon": -3.7, "src_lat": 40.4,
                       "nbr_fid": "u-1", "nbr_lon": -3.71, "nbr_lat": 40.41}],
        }))];
        let selection = build_map_selection(&outputs, &catalog(), None);
        assert_eq!(by_layer(&selection), json!({"portales/source": ["1"], "arquetas/neighbor": ["u-1"]}));
        let line = &selection["features"][0];
        assert_eq!(line["properties"]["_feature_type"], "connection");
        assert_eq!(line["geometry"]["coordinates"], json!([[-3.7, 40.4], [-3.71, 40.41]]));
    }

    #[test]
    fn network_trace_selects_path_segments_and_endpoints() {
        let outputs = [step("s1", "spatial.network_trace", json!({
            "layer": "tramos", "path_found": true, "segment_ids": [3, 4, 4, 5],
            "start_point": {"lon": -3.7, "lat": 40.4}, "end_point": {"lon": -3.6, "lat": 40.5},
        }))];
        let selection = build_map_selection(&outputs, &catalog(), None);
        assert_eq!(by_layer(&selection), json!({"tramos/result": ["3", "4", "5"]}));
        let kinds: Vec<&str> = selection["features"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["geometry"]["type"].as_str().unwrap())
            .collect();
        assert_eq!(kinds, ["Point", "Point"]);
    }

    #[test]
    fn service_area_selects_reachable_segments() {
        let outputs = [step("s1", "spatial.network_service_area", json!({
            "layer": "tramos", "reachable_segment_ids": ["T-1"], "start_point": {"lon": 1, "lat": 2},
        }))];
        let selection = build_map_selection(&outputs, &catalog(), None);
        assert_eq!(by_layer(&selection), json!({"tramos/result": ["T-1"]}));
        assert_eq!(selection["features"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn context_pack_reads_nested_results() {
        let outputs = [step("s1", "spatial.context_pack", json!({
            "nearby": [
                {"ok": true, "data": {"layer": "portales", "items": [{"id": 5}]}},
                {"ok": false, "data": {"layer": "portales", "items": [{"id": 6}]}},
            ],
            "intersections": [],
        }))];
        let selection = build_map_selection(&outputs, &catalog(), None);
        assert_eq!(by_layer(&selection), json!({"portales/result": ["5"]}));
    }

    #[test]
    fn ignores_failed_steps_and_layers_outside_the_catalog() {
        let mut failed = step("s1", "spatial.query_layer", json!({"layer": "portales", "items": [{"id": 1}]}));
        failed["ok"] = json!(false);
        let outputs = [
            failed,
            step("s2", "spatial.query_layer", json!({"layer": "pg_shadow", "items": [{"id": 1}]})),
            step("s3", "spatial.aggregate", json!({"layer": "portales", "groups": [{"count": 3}]})),
            json!({"type": "final"}),
        ];
        assert_eq!(build_map_selection(&outputs, &catalog(), None)["layers"], json!([]));
    }

    #[test]
    fn result_id_is_not_repeated_with_another_role() {
        let outputs = [
            step("s1", "spatial.query_layer", json!({"layer": "portales", "items": [{"id": 1}, {"id": 2}]})),
            step("s2", "spatial.nearest_neighbor", json!({
                "source_layer": "portales", "neighbor_layer": "arquetas",
                "pairs": [{"src_fid": 1, "nbr_fid": "u-1"}],
            })),
        ];
        let selection = by_layer(&build_map_selection(&outputs, &catalog(), None));
        assert_eq!(selection["portales/result"], json!(["1", "2"]));
        assert!(selection.get("portales/source").is_none());
    }

    #[test]
    fn caps_ids_per_layer() {
        let items: Vec<Value> = (0..MAX_IDS_PER_LAYER + 50).map(|i| json!({"id": i})).collect();
        let outputs = [step("s1", "spatial.query_layer", json!({"layer": "portales", "items": items}))];
        let selection = build_map_selection(&outputs, &catalog(), None);
        assert_eq!(selection["layers"][0]["ids"].as_array().unwrap().len(), MAX_IDS_PER_LAYER);
        assert_eq!(selection["truncated"], true);
    }
}
