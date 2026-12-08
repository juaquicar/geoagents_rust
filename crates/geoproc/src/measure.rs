//! `spatial.measure`: geometric metrics of the features of a layer: length
//! (lines), area and perimeter (polygons), or just the count (points).

use async_trait::async_trait;
use geoagents_common::gis::{quote_col, P};
use geoagents_common::util::arg_str;
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult};
use serde_json::{json, Value};

use crate::helpers::{bbox_of, bbox_schema, clamped, concat, fail, filters_arg, push_bbox, raw, FilterSql, Layer};

pub struct SpatialMeasureTool;

#[async_trait]
impl Tool for SpatialMeasureTool {
    fn name(&self) -> &'static str {
        "spatial.measure"
    }

    fn description(&self) -> &'static str {
        "Computes geometric metrics (length, area, perimeter) of the features of a layer. \
         Returns totals and statistics (min/max/avg) per feature or grouped by a field. \
         Measures are computed in meters/m² using ST_Length/ST_Area on geography (EPSG:4326)."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "layer": {
                    "type": "string",
                    "description": "Layer name (from gis_layers_catalog).",
                },
                "group_by": {
                    "type": "string",
                    "description": "Field to group the metrics by (must be in filter_fields). \
                                    If omitted, returns totals for the whole layer.",
                },
                "bbox": bbox_schema("Optional spatial filter (WGS84)."),
                "filters": {
                    "type": "object",
                    "description": "Optional attribute filters {field: value}.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of groups to return when group_by is used (1-200, default 50).",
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

        let group_by = Some(arg_str(args, "group_by")).filter(|field| !field.is_empty());
        let limit = clamped(args, "limit", 50, 1, 200);

        let layer = Layer::new(ctx, cfg);
        let geom_kind = layer.geometry_kind();
        let qgeom = &layer.qgeom;
        let geom_4326 = layer.geom_4326("");

        if let Some(field) = &group_by {
            if !layer.filter_fields.contains(field) {
                return fail(format!("group_by field not allowed: {field}"));
            }
        }

        let mut where_clauses = vec![format!("{qgeom} IS NOT NULL")];
        let mut params = Vec::new();
        if let Some(bbox) = bbox_of(args.get("bbox"))? {
            push_bbox(qgeom, layer.srid, bbox, &mut where_clauses, &mut params);
        }
        let Some(filters) = filters_arg(args, "filters") else {
            return fail("filters must be an object");
        };
        if let Err(error) = FilterSql::new("", "filter not allowed").apply(
            &filters,
            &layer.filter_fields,
            &mut where_clauses,
            &mut params,
        ) {
            return fail(error);
        }
        let where_sql = where_clauses.join(" AND ");

        // The metrics depend on the kind of geometry; points only have a count.
        let is_line = geom_kind.contains("line") || geom_kind.contains("string");
        let is_poly = geom_kind.contains("polygon");
        let geo_expr = format!("{geom_4326}::geography");

        let mut metric_parts = vec!["COUNT(*)::int AS feature_count".to_string()];
        if is_line {
            metric_parts.extend([
                format!("SUM(ST_Length({geo_expr}))::float AS total_length_m"),
                format!("AVG(ST_Length({geo_expr}))::float AS avg_length_m"),
                format!("MIN(ST_Length({geo_expr}))::float AS min_length_m"),
                format!("MAX(ST_Length({geo_expr}))::float AS max_length_m"),
            ]);
        } else if is_poly {
            metric_parts.extend([
                format!("SUM(ST_Area({geo_expr}))::float AS total_area_m2"),
                format!("AVG(ST_Area({geo_expr}))::float AS avg_area_m2"),
                format!("MIN(ST_Area({geo_expr}))::float AS min_area_m2"),
                format!("MAX(ST_Area({geo_expr}))::float AS max_area_m2"),
                format!("SUM(ST_Perimeter({geo_expr}))::float AS total_perimeter_m"),
            ]);
        }
        let metrics_sql = metric_parts.join(", ");
        let table = &layer.table;
        let geometry_type = if is_line {
            "line"
        } else if is_poly {
            "polygon"
        } else {
            "point"
        };

        let mut data = json!({
            "layer": layer_name,
            "geometry_type": geometry_type,
            "bbox": raw(args, "bbox"),
            "filters": filters,
            "group_by": group_by,
        });

        let mut conn = ctx.gis(&[&layer.cfg]).await?;
        match &group_by {
            Some(field) => {
                let qgb = quote_col(field);
                let sql = format!(
                    "SELECT {qgb}, {metrics_sql}
                     FROM {table}
                     WHERE {where_sql}
                     GROUP BY {qgb}
                     ORDER BY feature_count DESC
                     LIMIT %s"
                );
                let groups = conn.fetch_all(&sql, &concat(&[&params, &[P::Int(limit)]])).await?;
                let group_count = groups.len();
                data["groups"] = json!(groups);
                data["group_count"] = json!(group_count);
            }
            None => {
                let sql = format!("SELECT {metrics_sql} FROM {table} WHERE {where_sql}");
                let totals = conn.fetch_optional(&sql, &params).await?.unwrap_or_default();
                data["totals"] = Value::Object(totals);
            }
        }
        Ok(ToolResult::ok(data))
    }
}
