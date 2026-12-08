//! `spatial.convex_hull`: the convex hull of the features of a layer, or of a
//! filtered subset.

use async_trait::async_trait;
use geoagents_common::util::{arg_str, as_i64};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult};
use serde_json::{json, Value};

use crate::helpers::{bbox_of, bbox_schema, bool_arg, fail, filters_arg, push_bbox, raw, FilterSql, Layer};

pub struct SpatialConvexHullTool;

#[async_trait]
impl Tool for SpatialConvexHullTool {
    fn name(&self) -> &'static str {
        "spatial.convex_hull"
    }

    fn description(&self) -> &'static str {
        "Computes the convex hull (ST_ConvexHull) of all the features of a layer \
         or of a filtered subset. Returns the resulting GeoJSON polygon, its area in m², \
         the number of features included and the centroid."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "layer": {
                    "type": "string",
                    "description": "Layer name (from gis_layers_catalog).",
                },
                "bbox": bbox_schema("Optional spatial filter (WGS84)."),
                "filters": {
                    "type": "object",
                    "description": "Optional attribute filters {field: value}.",
                },
                "include_geom": {
                    "type": "boolean",
                    "description": "If true, includes the GeoJSON geometry of the hull.",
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
        let include_geom = bool_arg(args, "include_geom", true);

        let layer = Layer::new(ctx, cfg);
        let qgeom = &layer.qgeom;
        let geom_4326 = layer.geom_4326("");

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

        let hull_geom = format!("ST_ConvexHull(ST_Collect({geom_4326}))");
        let mut select_parts = vec![
            "COUNT(*)::int AS feature_count".to_string(),
            format!("ST_Area({hull_geom}::geography)::float AS hull_area_m2"),
            format!("ST_X(ST_Centroid({hull_geom}))::float AS centroid_lon"),
            format!("ST_Y(ST_Centroid({hull_geom}))::float AS centroid_lat"),
        ];
        if include_geom {
            select_parts.push(format!("ST_AsGeoJSON({hull_geom}) AS hull_geom"));
        }
        let sql = format!("SELECT {} FROM {} WHERE {where_sql}", select_parts.join(", "), layer.table);

        let mut conn = ctx.gis(&[&layer.cfg]).await?;
        let row = conn.fetch_optional(&sql, &params).await?;
        let Some(row) = row.filter(|row| row.get("feature_count").and_then(as_i64).unwrap_or(0) != 0) else {
            return fail("No features found to compute convex hull");
        };
        let column = |name: &str| row.get(name).cloned().unwrap_or(Value::Null);

        let mut data = json!({
            "layer": layer_name,
            "bbox": raw(args, "bbox"),
            "filters": filters,
            "feature_count": column("feature_count"),
            "hull_area_m2": column("hull_area_m2"),
            "centroid_lon": column("centroid_lon"),
            "centroid_lat": column("centroid_lat"),
        });
        if include_geom {
            data["hull_geom"] = column("hull_geom");
        }
        Ok(ToolResult::ok(data))
    }
}
