//! `spatial.voronoi`: Voronoi polygons of a point layer. Each polygon is the
//! zone closest to its origin point.

use async_trait::async_trait;
use geoagents_common::gis::{quote_col, P};
use geoagents_common::util::arg_str;
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult};
use serde_json::{json, Value};

use crate::helpers::{
    bbox_of, bbox_schema, bool_arg, clamped, concat, fail, filters_arg, push_bbox, raw, FilterSql, Layer,
};

pub struct SpatialVoronoiTool;

#[async_trait]
impl Tool for SpatialVoronoiTool {
    fn name(&self) -> &'static str {
        "spatial.voronoi"
    }

    fn description(&self) -> &'static str {
        "Generates Voronoi polygons (ST_VoronoiPolygons) from a point layer. \
         Each polygon covers the area closest to its origin point. \
         Returns each polygon with its area in m² and the attributes of the origin point."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "layer": {
                    "type": "string",
                    "description": "Name of the point layer (from gis_layers_catalog).",
                },
                "bbox": bbox_schema("Optional spatial filter (WGS84). Clips the resulting polygons."),
                "filters": {
                    "type": "object",
                    "description": "Optional attribute filters {field: value}.",
                },
                "include_geom": {
                    "type": "boolean",
                    "description": "If true, includes the GeoJSON geometry of each Voronoi polygon.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of polygons to return (1-500, default 200).",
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

        let layer = Layer::new(ctx, cfg);
        let geom_kind = layer.geometry_kind();
        if !matches!(geom_kind.as_str(), "point" | "multipoint" | "") {
            return fail(format!("spatial.voronoi requires a point layer, got geometry_kind='{geom_kind}'"));
        }

        let include_geom = bool_arg(args, "include_geom", true);
        let limit = clamped(args, "limit", 200, 1, 500);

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

        // Attributes of the origin point: plain columns in the `pts` CTE,
        // prefixed in the outer SELECT.
        let attr_columns: String = layer.fields.iter().map(|f| format!(", {}", quote_col(f))).collect();
        let attr_select: String = layer.fields.iter().map(|f| format!(", pts.{}", quote_col(f))).collect();
        let geom_select = if include_geom {
            ", ST_AsGeoJSON(ST_Intersection(vp.geom, hull.geom_hull))::text AS voronoi_geom"
        } else {
            ""
        };

        // Each Voronoi polygon is matched with the point it contains, and
        // clipped to the convex hull of the points.
        let sql = format!(
            "WITH pts AS (
                 SELECT
                     {qid} AS fid,
                     {geom_4326} AS geom_4326
                     {attr_columns}
                 FROM {table}
                 WHERE {where_sql}
             ),
             hull AS (
                 SELECT ST_ConvexHull(ST_Collect(geom_4326)) AS geom_hull FROM pts
             ),
             voronoi AS (
                 SELECT
                     (ST_Dump(ST_VoronoiPolygons(ST_Collect(geom_4326)))).geom AS geom
                 FROM pts
             )
             SELECT
                 pts.fid,
                 ST_Area(ST_Intersection(vp.geom, hull.geom_hull)::geography)::float AS voronoi_area_m2
                 {attr_select}
                 {geom_select}
             FROM pts
             CROSS JOIN hull
             JOIN voronoi vp ON ST_Within(pts.geom_4326, vp.geom)
             ORDER BY pts.fid
             LIMIT %s",
            qid = layer.qid(),
            table = layer.table,
        );

        let mut conn = ctx.gis(&[&layer.cfg]).await?;
        let polygons = conn.fetch_all(&sql, &concat(&[&params, &[P::Int(limit)]])).await?;

        Ok(ToolResult::ok(json!({
            "layer": layer_name,
            "bbox": raw(args, "bbox"),
            "filters": filters,
            "polygon_count": polygons.len(),
            "include_geom": include_geom,
            "polygons": polygons,
        })))
    }
}
