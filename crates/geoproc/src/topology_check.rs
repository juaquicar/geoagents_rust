//! `spatial.topology_check`: topology problems of a layer: null, empty or
//! invalid geometries and, optionally, overlaps between its features.

use async_trait::async_trait;
use geoagents_common::gis::{quote_col, P};
use geoagents_common::util::{arg_str, as_i64};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult};
use serde_json::{json, Value};

use crate::helpers::{bbox_of, bbox_schema, bool_arg, clamped, concat, fail, push_bbox, raw, Layer};

pub struct SpatialTopologyCheckTool;

#[async_trait]
impl Tool for SpatialTopologyCheckTool {
    fn name(&self) -> &'static str {
        "spatial.topology_check"
    }

    fn description(&self) -> &'static str {
        "Detects topology problems in a layer: invalid geometries (ST_IsValid), \
         empty geometries (ST_IsEmpty), and overlaps between features (ST_Overlaps). \
         Returns a summary with counts and the list of problematic features."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "layer": {
                    "type": "string",
                    "description": "Layer name (from gis_layers_catalog).",
                },
                "check_overlaps": {
                    "type": "boolean",
                    "description": "If true, also detects overlaps between features of the same layer. \
                                    Can be slow on large layers. Default false.",
                },
                "bbox": bbox_schema("Optional spatial filter (WGS84)."),
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of features with errors to return (1-200, default 50).",
                },
            },
            "required": ["layer"],
        })
    }

    async fn invoke(&self, ctx: &Ctx, args: &JsonMap) -> anyhow::Result<ToolResult> {
        let layer_name = arg_str(args, "layer");
        if layer_name.is_empty() {
            return fail("layer is required");
        }
        let Some(cfg) = ctx.layer_cfg(&layer_name) else {
            return fail(format!("Unknown layer: {layer_name}"));
        };

        let check_overlaps = bool_arg(args, "check_overlaps", false);
        let limit = clamped(args, "limit", 50, 1, 200);

        let layer = Layer::new(ctx, cfg);
        let qgeom = &layer.qgeom;
        let geom_4326 = layer.geom_4326("");
        let qid = layer.qid();
        let table = &layer.table;

        let mut where_clauses = Vec::new();
        let mut params = Vec::new();
        if let Some(bbox) = bbox_of(args.get("bbox"))? {
            push_bbox(qgeom, layer.srid, bbox, &mut where_clauses, &mut params);
        }
        let where_sql = if where_clauses.is_empty() { "TRUE".to_string() } else { where_clauses.join(" AND ") };
        let limit_params = concat(&[&params, &[P::Int(limit)]]);

        let mut conn = ctx.gis(&[&layer.cfg]).await?;

        // 1. Features in range.
        let count_sql = format!("SELECT COUNT(*)::int FROM {table} WHERE {where_sql}");
        let total_features = conn.fetch_value(&count_sql, &params).await?;

        // 2. Null, empty and invalid geometries (with at most 5 attributes).
        let attr_sel: String = layer.fields.iter().take(5).map(|f| format!(", {}", quote_col(f))).collect();
        let is_invalid = format!("({qgeom} IS NULL OR ST_IsEmpty({qgeom}) OR NOT ST_IsValid({qgeom}))");
        let invalid_sql = format!(
            "SELECT
                 {qid} AS fid,
                 ST_X(ST_Centroid({geom_4326}))::float AS centroid_lon,
                 ST_Y(ST_Centroid({geom_4326}))::float AS centroid_lat
                 {attr_sel},
                 CASE WHEN {qgeom} IS NULL THEN 'null_geometry'
                      WHEN ST_IsEmpty({qgeom}) THEN 'empty_geometry'
                      ELSE 'invalid: ' || ST_IsValidReason({qgeom})
                 END AS issue
             FROM {table}
             WHERE {where_sql}
               AND {is_invalid}
             LIMIT %s"
        );
        let invalid_rows = conn.fetch_all(&invalid_sql, &limit_params).await?;

        let count_invalid_sql = format!("SELECT COUNT(*)::int FROM {table} WHERE {where_sql} AND {is_invalid}");
        let total_invalid = conn.fetch_value(&count_invalid_sql, &params).await?;

        // 3. Overlaps (optional, expensive). As in the original, the SQL is
        // built by prefixing the expressions of the single-table queries with
        // the alias; a failure of this query is reported as -1 pairs.
        let mut overlap_rows = Vec::new();
        let mut total_overlapping_pairs: i64 = 0;
        if check_overlaps {
            let overlap_where = if where_sql == "TRUE" {
                "TRUE".to_string()
            } else {
                format!("a.{}", where_sql.replace(qgeom.as_str(), &format!("a.{qgeom}")))
            };
            let overlap_sql = format!(
                "SELECT
                     a.{qid} AS fid_a,
                     b.{qid} AS fid_b,
                     ST_Area(ST_Intersection(a.{geom_4326}, b.{geom_4326})::geography)::float AS overlap_area_m2
                 FROM {table} a
                 JOIN {table} b
                     ON a.{qid} < b.{qid}
                     AND ST_Overlaps(a.{qgeom}, b.{qgeom})
                 WHERE {overlap_where}
                 LIMIT %s"
            );
            match conn.fetch_all(&overlap_sql, &limit_params).await {
                Ok(rows) => {
                    total_overlapping_pairs = rows.len() as i64;
                    overlap_rows = rows;
                }
                Err(_) => total_overlapping_pairs = -1,
            }
        }

        let is_clean = as_i64(&total_invalid) == Some(0) && (!check_overlaps || total_overlapping_pairs == 0);

        let mut data = json!({
            "layer": layer_name,
            "bbox": raw(args, "bbox"),
            "total_features_checked": total_features,
            "is_topologically_clean": is_clean,
            "invalid_geometry_count": total_invalid,
            "invalid_features": invalid_rows,
        });
        if check_overlaps {
            data["overlapping_pairs_count"] = json!(total_overlapping_pairs);
            data["overlapping_pairs"] = json!(overlap_rows);
        }
        Ok(ToolResult::ok(data))
    }
}
