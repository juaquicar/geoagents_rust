//! `spatial.within_distance`: the features of the source layer that are less
//! than X meters away from at least one feature of the reference layer.

use async_trait::async_trait;
use geoagents_common::gis::{quote_col, P};
use geoagents_common::util::{arg_str, as_f64, num, truthy};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult};
use serde_json::{json, Value};

use crate::helpers::{
    bbox_of, bbox_schema, bool_arg, clamped, concat, fail, filters_arg, push_bbox, raw, FilterSql, Layer,
};

pub struct SpatialWithinDistanceTool;

#[async_trait]
impl Tool for SpatialWithinDistanceTool {
    fn name(&self) -> &'static str {
        "spatial.within_distance"
    }

    fn description(&self) -> &'static str {
        "Returns the features of source_layer that lie less than distance_m meters \
         from at least one feature of reference_layer (ST_DWithin in EPSG:3857). \
         Useful for finding features of one layer that are close to those of another."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "source_layer": {
                    "type": "string",
                    "description": "Layer whose features are evaluated.",
                },
                "reference_layer": {
                    "type": "string",
                    "description": "Reference layer. Checks whether each source feature is close to any feature of this layer.",
                },
                "distance_m": {
                    "type": "number",
                    "description": "Maximum distance in meters.",
                },
                "bbox": bbox_schema("Spatial filter on source_layer (WGS84)."),
                "source_filters": {
                    "type": "object",
                    "description": "Attribute filters on source_layer.",
                },
                "reference_filters": {
                    "type": "object",
                    "description": "Attribute filters on reference_layer.",
                },
                "include_min_distance": {
                    "type": "boolean",
                    "description": "If true (default), includes the minimum distance to the nearest neighbor in reference_layer and returns the closest features first.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of features to return (1-500, default 100).",
                },
            },
            "required": ["source_layer", "reference_layer", "distance_m"],
        })
    }

    async fn invoke(&self, ctx: &Ctx, args: &JsonMap) -> anyhow::Result<ToolResult> {
        let src_name = arg_str(args, "source_layer");
        let ref_name = arg_str(args, "reference_layer");
        let distance_arg = raw(args, "distance_m");

        if src_name.is_empty() {
            return fail("source_layer is required");
        }
        if ref_name.is_empty() {
            return fail("reference_layer is required");
        }
        if !truthy(&distance_arg) {
            return fail("distance_m must be greater than 0");
        }
        let distance_m = as_f64(&distance_arg).ok_or_else(|| anyhow::anyhow!("distance_m must be a number"))?;
        if distance_m <= 0.0 {
            return fail("distance_m must be greater than 0");
        }

        let Some(src_cfg) = ctx.layer_cfg(&src_name) else {
            return fail(format!("Unknown source_layer: {src_name}"));
        };
        let Some(ref_cfg) = ctx.layer_cfg(&ref_name) else {
            return fail(format!("Unknown reference_layer: {ref_name}"));
        };

        let include_min_dist = bool_arg(args, "include_min_distance", true);
        let limit = clamped(args, "limit", 100, 1, 500);

        let src = Layer::new(ctx, src_cfg);
        let reference = Layer::new(ctx, ref_cfg);
        // Table prefixes: the subqueries (EXISTS, min distance) are correlated.
        let src_geom = src.geom("src.");
        let src_geom_4326 = src.geom_4326("src.");
        let ref_geom_4326 = reference.geom_4326("ref.");

        let mut src_where = vec![format!("{src_geom} IS NOT NULL")];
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

        let mut ref_where = vec![format!("{} IS NOT NULL", reference.geom("ref."))];
        let mut ref_params = Vec::new();
        let Some(ref_filters) = filters_arg(args, "reference_filters") else {
            return fail("reference_filters must be an object");
        };
        if let Err(error) = FilterSql::new("ref.", "reference filter not allowed").apply(
            &ref_filters,
            &reference.filter_fields,
            &mut ref_where,
            &mut ref_params,
        ) {
            return fail(error);
        }

        let src_where_sql = src_where.join(" AND ");
        let ref_where_sql = ref_where.join(" AND ");
        let src_attr_sel: String = src.fields.iter().map(|f| format!(", src.{}", quote_col(f))).collect();
        let src_3857 = format!("ST_Transform({src_geom_4326}, 3857)");
        let ref_3857 = format!("ST_Transform({ref_geom_4326}, 3857)");
        let (src_table, ref_table, src_id) = (&src.table, &reference.table, src.qid());

        let min_dist_sel = if include_min_dist {
            format!(
                ",
                 (SELECT MIN(ST_Distance({src_3857}, {ref_3857}))
                  FROM {ref_table} ref
                  WHERE {ref_where_sql})::float AS min_distance_m"
            )
        } else {
            String::new()
        };
        // The closest first: when the limit cuts the list, the ones that
        // matter most stay, not the ones with the lowest id.
        let order_sql = if include_min_dist { "min_distance_m ASC NULLS LAST, fid" } else { "fid" };
        let exists_sql = format!(
            "EXISTS (
                 SELECT 1 FROM {ref_table} ref
                 WHERE {ref_where_sql}
                   AND ST_DWithin({src_3857}, {ref_3857}, %s)
             )"
        );

        let sql = format!(
            "SELECT
                 src.{src_id} AS fid,
                 ST_X({src_geom_4326})::float AS centroid_lon,
                 ST_Y({src_geom_4326})::float AS centroid_lat
                 {src_attr_sel}
                 {min_dist_sel}
             FROM {src_table} src
             WHERE {src_where_sql}
               AND {exists_sql}
             ORDER BY {order_sql}
             LIMIT %s"
        );
        let count_sql = format!(
            "SELECT COUNT(DISTINCT src.{src_id})::int
             FROM {src_table} src
             WHERE {src_where_sql}
               AND {exists_sql}"
        );

        // Order of the SQL: min distance subquery of the SELECT (if any) →
        // source WHERE → EXISTS (reference filters, distance) → LIMIT.
        let count_params = concat(&[&params, &ref_params, &[P::Float(distance_m)]]);
        let min_dist_params: &[P] = if include_min_dist { &ref_params } else { &[] };
        let all_params = concat(&[min_dist_params, &count_params, &[P::Int(limit)]]);

        let mut conn = ctx.gis(&[&src.cfg, &reference.cfg]).await?;
        let features = conn.fetch_all(&sql, &all_params).await?;
        let total = conn.fetch_value(&count_sql, &count_params).await?;

        Ok(ToolResult::ok(json!({
            "source_layer": src_name,
            "reference_layer": ref_name,
            "distance_m": num(distance_m),
            "bbox": raw(args, "bbox"),
            "total_within_distance": total,
            "returned": features.len(),
            "limit": limit,
            "features": features,
        })))
    }
}
