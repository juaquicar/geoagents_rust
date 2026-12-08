//! `spatial.centroid`: the centroid (representative point) of each feature of
//! a layer, with its attributes.

use async_trait::async_trait;
use geoagents_common::gis::{quote_col, P};
use geoagents_common::util::{arg_i64, arg_str};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult};
use serde_json::{json, Value};

use crate::helpers::{bbox_of, bbox_schema, clamped, concat, fail, filters_arg, push_bbox, raw, FilterSql, Layer};

pub struct SpatialCentroidTool;

#[async_trait]
impl Tool for SpatialCentroidTool {
    fn name(&self) -> &'static str {
        "spatial.centroid"
    }

    fn description(&self) -> &'static str {
        "Extracts the centroid (representative point) of each feature of a GIS layer. \
         Returns the lon/lat coordinates of the centroid together with the feature attributes. \
         Useful for getting coordinates of polygons or lines, or as input for later analysis."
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
                    "description": "Optional attribute filters. Same format as spatial.query_layer.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of features to return (1-500, default 100).",
                },
                "offset": {
                    "type": "integer",
                    "description": "Offset for pagination.",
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

        let limit = clamped(args, "limit", 100, 1, 500);
        let offset = arg_i64(args, "offset", 0).max(0);
        let Some(filters) = filters_arg(args, "filters") else {
            return fail("filters must be an object");
        };

        let layer = Layer::new(ctx, cfg);
        let qgeom = &layer.qgeom;
        let geom4326 = layer.geom_4326("");

        let mut where_clauses = vec![format!("{qgeom} IS NOT NULL")];
        let mut params = Vec::new();
        if let Some(bbox) = bbox_of(args.get("bbox"))? {
            push_bbox(qgeom, layer.srid, bbox, &mut where_clauses, &mut params);
        }
        if let Err(error) = FilterSql::new("", "filter not allowed").skipping_empty_lists().apply(
            &filters,
            &layer.filter_fields,
            &mut where_clauses,
            &mut params,
        ) {
            return fail(error);
        }
        let where_sql = where_clauses.join(" AND ");

        let qid = layer.qid();
        let select_fields_sql = std::iter::once(qid.clone())
            .chain(layer.fields.iter().map(|f| quote_col(f)))
            .collect::<Vec<_>>()
            .join(", ");
        let table = &layer.table;

        let count_sql = format!("SELECT COUNT(*)::int FROM {table} WHERE {where_sql}");
        let items_sql = format!(
            "SELECT
               {select_fields_sql},
               ST_X(ST_Centroid({geom4326}))::float AS centroid_lon,
               ST_Y(ST_Centroid({geom4326}))::float AS centroid_lat,
               GeometryType({qgeom}) AS geom_type
             FROM {table}
             WHERE {where_sql}
             ORDER BY {qid}
             LIMIT %s OFFSET %s"
        );

        let mut conn = ctx.gis(&[&layer.cfg]).await?;
        let count_total = conn.fetch_value(&count_sql, &params).await?;
        let items = conn.fetch_all(&items_sql, &concat(&[&params, &[P::Int(limit), P::Int(offset)]])).await?;

        Ok(ToolResult::ok(json!({
            "layer": layer_name,
            "bbox": raw(args, "bbox"),
            "filters": filters,
            "count_total": count_total,
            "limit": limit,
            "offset": offset,
            "items": items,
        })))
    }
}
