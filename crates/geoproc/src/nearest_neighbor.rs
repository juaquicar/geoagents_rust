//! `spatial.nearest_neighbor`: for each feature of the source layer, the
//! nearest feature of the neighbor layer and the distance in meters.

use async_trait::async_trait;
use geoagents_common::gis::{geom_to_4326, quote_col, P};
use geoagents_common::util::{arg_str, as_f64, truthy};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult};
use serde_json::{json, Value};

use crate::helpers::{
    bbox_of, bbox_schema, clamped, concat, fail, filters_arg, push_bbox, py_str, raw, FilterSql, Layer,
};

pub struct SpatialNearestNeighborTool;

#[async_trait]
impl Tool for SpatialNearestNeighborTool {
    fn name(&self) -> &'static str {
        "spatial.nearest_neighbor"
    }

    fn description(&self) -> &'static str {
        "For each feature of the source layer (source_layer) returns the nearest feature \
         of the neighbor layer (neighbor_layer) using a KNN index (<-> operator). \
         Returns the distance in meters and the attributes of the nearest neighbor."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "source_layer": {
                    "type": "string",
                    "description": "Layer whose features are used as origins.",
                },
                "neighbor_layer": {
                    "type": "string",
                    "description": "Layer in which to search for the nearest neighbor of each origin feature.",
                },
                "neighbor_fields": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Fields of neighbor_layer to include in the result (must be in filter_fields).",
                },
                "max_distance_m": {
                    "type": "number",
                    "description": "Maximum distance in meters. Features with no neighbor within that range are omitted.",
                },
                "bbox": bbox_schema("Spatial filter on the source layer (WGS84)."),
                "source_filters": {
                    "type": "object",
                    "description": "Attribute filters on the source layer.",
                },
                "neighbor_filters": {
                    "type": "object",
                    "description": "Attribute filters on the neighbor layer.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of (origin, neighbor) pairs to return (1-500, default 100).",
                },
            },
            "required": ["source_layer", "neighbor_layer"],
        })
    }

    async fn invoke(&self, ctx: &Ctx, args: &JsonMap) -> anyhow::Result<ToolResult> {
        let src_name = arg_str(args, "source_layer");
        let nbr_name = arg_str(args, "neighbor_layer");
        if src_name.is_empty() {
            return fail("source_layer is required");
        }
        if nbr_name.is_empty() {
            return fail("neighbor_layer is required");
        }
        let Some(src_cfg) = ctx.layer_cfg(&src_name) else {
            return fail(format!("Unknown source_layer: {src_name}"));
        };
        let Some(nbr_cfg) = ctx.layer_cfg(&nbr_name) else {
            return fail(format!("Unknown neighbor_layer: {nbr_name}"));
        };

        let neighbor_fields: Vec<String> = match args.get("neighbor_fields").filter(|v| truthy(v)) {
            None => vec![],
            Some(Value::Array(items)) => items.iter().map(py_str).collect(),
            Some(_) => anyhow::bail!("neighbor_fields must be an array"),
        };
        let max_dist = raw(args, "max_distance_m");
        let limit = clamped(args, "limit", 100, 1, 500);

        let src = Layer::new(ctx, src_cfg);
        let nbr = Layer::new(ctx, nbr_cfg);
        // Table prefixes: both layers may share the name of the geometry column.
        let src_geom = src.geom("src.");
        let nbr_geom = nbr.geom("nbr.");

        let mut allowed_nbr = nbr.filter_fields.clone();
        allowed_nbr.extend(nbr.fields.iter().cloned());
        if let Some(field) = neighbor_fields.iter().find(|field| !allowed_nbr.contains(*field)) {
            return fail(format!("neighbor_field not allowed: {field}"));
        }

        // Null, empty or wrong-SRID geometries are left out on both sides, to
        // avoid ST_Transform errors in rows with out-of-range coordinates.
        let mut src_where = vec![
            format!("{src_geom} IS NOT NULL"),
            format!("NOT ST_IsEmpty({src_geom})"),
            format!("ST_SRID({src_geom}) = {}", src.srid),
        ];
        let mut params = Vec::new();
        if let Some(bbox) = bbox_of(args.get("bbox"))? {
            push_bbox(&src_geom, src.srid, bbox, &mut src_where, &mut params);
        }
        let Some(src_filters) = filters_arg(args, "source_filters") else {
            return fail("source_filters must be an object");
        };
        if let Err(error) = FilterSql::new("src.", "source filter not allowed").apply(
            &src_filters,
            &src.filter_fields,
            &mut src_where,
            &mut params,
        ) {
            return fail(error);
        }

        let mut nbr_where = vec![
            format!("{nbr_geom} IS NOT NULL"),
            format!("NOT ST_IsEmpty({nbr_geom})"),
            format!("ST_SRID({nbr_geom}) = {}", nbr.srid),
        ];
        let mut nbr_params = Vec::new();
        let Some(nbr_filters) = filters_arg(args, "neighbor_filters") else {
            return fail("neighbor_filters must be an object");
        };
        if let Err(error) = FilterSql::new("nbr.", "neighbor filter not allowed").apply(
            &nbr_filters,
            &nbr.filter_fields,
            &mut nbr_where,
            &mut nbr_params,
        ) {
            return fail(error);
        }

        let src_where_sql = src_where.join(" AND ");
        let nbr_where_sql = nbr_where.join(" AND ");

        let src_attr_sel: String =
            src.fields.iter().map(|f| format!(", src.{} AS src_{f}", quote_col(f))).collect();
        let nbr_attr_sel: String =
            neighbor_fields.iter().map(|f| format!(", nbr.{} AS nbr_{f}", quote_col(f))).collect();

        // Centroid first, in the native SRID, and then the transform: in a
        // MULTIPOINT/MULTILINESTRING with a component out of range (e.g.
        // easting=2049 in ETRS89/UTM) the centroid averages the components and
        // falls inside the valid range even when one point does not.
        let src_centroid_4326 = geom_to_4326(&format!("ST_Centroid({src_geom})"), src.srid);
        let nbr_centroid_4326 = geom_to_4326(&format!("ST_Centroid({nbr_geom})"), nbr.srid);
        let src_geog = format!("{src_centroid_4326}::geography");
        let nbr_geog = format!("{nbr_centroid_4326}::geography");

        let mut max_dist_filter = String::new();
        let mut dist_params = Vec::new();
        if !max_dist.is_null() {
            max_dist_filter = if src.srid == nbr.srid && src.srid != 4326 {
                // Same projected CRS (metric units): native distance, without a
                // transform in the LATERAL, where the planner may evaluate it
                // before the SRID/IsEmpty filters have excluded invalid rows.
                format!("AND ST_DWithin({src_geom}, {nbr_geom}, %s)")
            } else {
                format!("AND ST_DWithin({src_geog}, {nbr_geog}, %s)")
            };
            let max_dist = as_f64(&max_dist).ok_or_else(|| anyhow::anyhow!("max_distance_m must be a number"))?;
            dist_params.push(P::Float(max_dist));
        }

        let sql = format!(
            "SELECT
                 src.{src_id} AS src_fid,
                 ST_X({src_centroid_4326})::float AS src_lon,
                 ST_Y({src_centroid_4326})::float AS src_lat
                 {src_attr_sel},
                 nbr.{nbr_id} AS nbr_fid,
                 ST_X({nbr_centroid_4326})::float AS nbr_lon,
                 ST_Y({nbr_centroid_4326})::float AS nbr_lat
                 {nbr_attr_sel},
                 ST_Distance({src_geog}, {nbr_geog})::float AS distance_m
             FROM {src_table} src
             CROSS JOIN LATERAL (
                 SELECT nbr.*
                 FROM {nbr_table} nbr
                 WHERE {nbr_where_sql}
                 {max_dist_filter}
                 ORDER BY {src_geom} <-> {nbr_geom}
                 LIMIT 1
             ) nbr
             WHERE {src_where_sql}
             ORDER BY distance_m
             LIMIT %s",
            src_id = src.qid(),
            nbr_id = nbr.qid(),
            src_table = src.table,
            nbr_table = nbr.table,
        );

        // Order of the SQL: LATERAL (neighbor filters, distance) → source WHERE → LIMIT.
        let all_params = concat(&[&nbr_params, &dist_params, &params, &[P::Int(limit)]]);

        let mut conn = ctx.gis(&[&src.cfg, &nbr.cfg]).await?;
        let pairs = conn.fetch_all(&sql, &all_params).await?;

        Ok(ToolResult::ok(json!({
            "source_layer": src_name,
            "neighbor_layer": nbr_name,
            "max_distance_m": max_dist,
            "bbox": raw(args, "bbox"),
            "pair_count": pairs.len(),
            "pairs": pairs,
        })))
    }
}
