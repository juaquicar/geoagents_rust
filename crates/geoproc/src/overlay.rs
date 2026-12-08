//! `spatial.overlay`: geometric overlay of two polygon layers: intersect
//! (common zone), union (everything) or difference (A minus B, layer-wide).

use async_trait::async_trait;
use geoagents_common::gis::P;
use geoagents_common::util::{arg_str, as_f64, num, truthy};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult};
use serde_json::{json, Value};

use crate::helpers::{bbox_of, bbox_schema, bool_arg, concat, fail, filters_arg, push_bbox, raw, FilterSql, Layer};

const VALID_MODES: [&str; 3] = ["intersect", "union", "difference"];

/// Subquery with the union of the geometries of a layer (in 4326), and its
/// parameters. `Err` is the error text for the caller.
fn build_subquery(
    layer: &Layer,
    args: &JsonMap,
    filters_key: &str,
    bbox: Option<[f64; 4]>,
    alias: &str,
) -> Result<(String, Vec<P>), String> {
    let qgeom = &layer.qgeom;
    let mut where_clauses = vec![format!("{qgeom} IS NOT NULL")];
    let mut params = Vec::new();
    if let Some(bbox) = bbox {
        push_bbox(qgeom, layer.srid, bbox, &mut where_clauses, &mut params);
    }
    let filters = filters_arg(args, filters_key).ok_or("filters must be an object")?;
    let not_allowed = format!("filter not allowed in {alias}");
    FilterSql::new("", &not_allowed).apply(&filters, &layer.filter_fields, &mut where_clauses, &mut params)?;

    let subquery = format!(
        "(SELECT ST_Union({}) AS geom FROM {} WHERE {})",
        layer.geom_4326(""),
        layer.table,
        where_clauses.join(" AND ")
    );
    Ok((subquery, params))
}

pub struct SpatialOverlayTool;

#[async_trait]
impl Tool for SpatialOverlayTool {
    fn name(&self) -> &'static str {
        "spatial.overlay"
    }

    fn description(&self) -> &'static str {
        "Geometric overlay of two polygon layers (ST_Intersection / ST_Union / ST_Difference). \
         intersect: returns the fragments common to both layers. \
         union: combines all the geometries of both layers. \
         difference: returns the part of layer A not covered by layer B. \
         Returns the area in m² of the result and, optionally, the GeoJSON geometry."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "layer_a": {
                    "type": "string",
                    "description": "Base layer (from gis_layers_catalog).",
                },
                "layer_b": {
                    "type": "string",
                    "description": "Layer to overlay (from gis_layers_catalog).",
                },
                "mode": {
                    "type": "string",
                    "enum": VALID_MODES,
                    "description": "Type of overlay operation.",
                },
                "bbox": bbox_schema("Spatial filter (WGS84). Strongly recommended to limit the computation."),
                "filters_a": {
                    "type": "object",
                    "description": "Attribute filters for layer A.",
                },
                "filters_b": {
                    "type": "object",
                    "description": "Attribute filters for layer B.",
                },
                "include_geom": {
                    "type": "boolean",
                    "description": "If true, includes the GeoJSON geometry of the result.",
                },
            },
            "required": ["layer_a", "layer_b", "mode"],
        })
    }

    async fn invoke(&self, ctx: &Ctx, args: &JsonMap) -> anyhow::Result<ToolResult> {
        let layer_a_name = arg_str(args, "layer_a");
        let layer_b_name = arg_str(args, "layer_b");
        let mode = arg_str(args, "mode").to_lowercase();

        if layer_a_name.is_empty() {
            return fail("layer_a is required");
        }
        if layer_b_name.is_empty() {
            return fail("layer_b is required");
        }
        if !VALID_MODES.contains(&mode.as_str()) {
            return fail(format!("mode must be one of: {}", VALID_MODES.join(", ")));
        }
        let Some(cfg_a) = ctx.layer_cfg(&layer_a_name) else {
            return fail(format!("Unknown layer_a: {layer_a_name}"));
        };
        let Some(cfg_b) = ctx.layer_cfg(&layer_b_name) else {
            return fail(format!("Unknown layer_b: {layer_b_name}"));
        };

        let include_geom = bool_arg(args, "include_geom", false);
        let bbox = bbox_of(args.get("bbox"))?;
        let layer_a = Layer::new(ctx, cfg_a);
        let layer_b = Layer::new(ctx, cfg_b);

        let (subq_a, params_a) = match build_subquery(&layer_a, args, "filters_a", bbox, "layer_a") {
            Ok(built) => built,
            Err(error) => return fail(error),
        };
        let (subq_b, params_b) = match build_subquery(&layer_b, args, "filters_b", bbox, "layer_b") {
            Ok(built) => built,
            Err(error) => return fail(error),
        };

        let result_geom = match mode.as_str() {
            "intersect" => "ST_Intersection(a.geom, b.geom)",
            "union" => "ST_Union(a.geom, b.geom)",
            _ => "ST_Difference(a.geom, COALESCE(b.geom, 'GEOMETRYCOLLECTION EMPTY'::geometry))",
        };
        let geom_select = if include_geom {
            format!("ST_AsGeoJSON({result_geom}) AS result_geom")
        } else {
            "NULL AS result_geom".to_string()
        };

        let sql = format!(
            "SELECT
                 ST_Area({result_geom}::geography)::float AS result_area_m2,
                 ST_IsEmpty({result_geom}) AS is_empty,
                 {geom_select}
             FROM {subq_a} AS a, {subq_b} AS b"
        );

        let mut conn = ctx.gis(&[&layer_a.cfg, &layer_b.cfg]).await?;
        let Some(row) = conn.fetch_optional(&sql, &concat(&[&params_a, &params_b])).await? else {
            return fail("Overlay query returned no result");
        };

        let area = row.get("result_area_m2").and_then(as_f64).filter(|area| *area != 0.0).unwrap_or(0.0);
        let mut data = json!({
            "layer_a": layer_a_name,
            "layer_b": layer_b_name,
            "mode": mode,
            "bbox": raw(args, "bbox"),
            "result_area_m2": num(area),
            "is_empty": row.get("is_empty").map(truthy).unwrap_or(false),
        });
        if include_geom {
            if let Some(geom) = row.get("result_geom").filter(|geom| truthy(geom)) {
                data["result_geom"] = geom.clone();
            }
        }
        Ok(ToolResult::ok(data))
    }
}
