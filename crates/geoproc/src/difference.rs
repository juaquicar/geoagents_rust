//! `spatial.difference`: the geometry of a feature minus the geometries of
//! another layer that intersect it (ST_Difference).

use async_trait::async_trait;
use geoagents_common::gis::{quote_col, P};
use geoagents_common::util::{arg_str, truthy};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult};
use serde_json::{json, Value};

use crate::helpers::{concat, fail, filters_arg_strict, py_str, raw, FilterSql, Layer};

/// Columns of the result that are metrics, not attributes of the feature.
const METRIC_COLUMNS: [&str; 4] =
    ["original_area_m2", "difference_area_m2", "subtracted_features", "difference_geom"];

pub struct SpatialDifferenceTool;

#[async_trait]
impl Tool for SpatialDifferenceTool {
    fn name(&self) -> &'static str {
        "spatial.difference"
    }

    fn description(&self) -> &'static str {
        "Computes the geometric difference: the geometry of a source_layer feature \
         minus the union of the subtract_layer geometries that intersect it. \
         Returns the remaining geometry with its area. Ideal for computing 'free area' \
         or zones not covered by another layer."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "source_layer": {
                    "type": "string",
                    "description": "Layer that contains the base feature.",
                },
                "source_id": {
                    "description": "ID of the source_layer feature the difference is computed from.",
                },
                "subtract_layer": {
                    "type": "string",
                    "description": "Layer whose geometries are subtracted.",
                },
                "subtract_filters": {
                    "type": "object",
                    "description": "Optional attribute filters on subtract_layer.",
                },
                "include_geom": {
                    "type": "boolean",
                    "description": "If true, includes the remaining geometry (GeoJSON). Default true.",
                },
            },
            "required": ["source_layer", "source_id", "subtract_layer"],
        })
    }

    async fn invoke(&self, ctx: &Ctx, args: &JsonMap) -> anyhow::Result<ToolResult> {
        let src_name = arg_str(args, "source_layer");
        let sub_name = arg_str(args, "subtract_layer");
        let source_id = raw(args, "source_id");

        if src_name.is_empty() || sub_name.is_empty() {
            return fail("source_layer and subtract_layer are required");
        }
        if source_id.is_null() {
            return fail("source_id is required");
        }
        let Some(src_cfg) = ctx.layer_cfg(&src_name) else {
            return fail(format!("Unknown source_layer: {src_name}"));
        };
        let Some(sub_cfg) = ctx.layer_cfg(&sub_name) else {
            return fail(format!("Unknown subtract_layer: {sub_name}"));
        };

        let include_geom = args.get("include_geom").map(truthy).unwrap_or(true);
        let sub_filters = filters_arg_strict(args, "subtract_filters")?;

        let src = Layer::new(ctx, src_cfg);
        let sub = Layer::new(ctx, sub_cfg);
        // With aliases: both layers usually share the name of the geometry column.
        let src_4326 = src.geom_4326("a.");
        let sub_4326 = sub.geom_4326("b.");

        // Parameters of the JOIN (subtract filters): before the source_id of the WHERE.
        let mut params = Vec::new();
        let mut sub_where = vec![format!("{} IS NOT NULL", sub.geom("b."))];
        if let Err(error) = FilterSql::new("b.", "subtract_filters field not allowed").raw_values().apply(
            &sub_filters,
            &sub.filter_fields,
            &mut sub_where,
            &mut params,
        ) {
            return fail(error);
        }
        let sub_where_sql = sub_where.join(" AND ");

        let src_id = format!("a.{}", src.qid());
        let src_fields_sql: String = src.fields.iter().map(|f| format!(", a.{}", quote_col(f))).collect();

        let empty_geom = "ST_GeomFromText('GEOMETRYCOLLECTION EMPTY', 4326)";
        let diff_expr = format!("ST_Difference({src_4326}, COALESCE(ST_Union({sub_4326}), {empty_geom}))");
        let geom_sql = if include_geom {
            format!(", ST_AsGeoJSON({diff_expr}) AS difference_geom")
        } else {
            String::new()
        };

        let sql = format!(
            "SELECT
                 {src_id}
                 {src_fields_sql},
                 ST_Area({src_4326}::geography)::float AS original_area_m2,
                 ST_Area({diff_expr}::geography)::float AS difference_area_m2,
                 COUNT(b.{sub_id})::int AS subtracted_features
                 {geom_sql}
             FROM {src_table} a
             LEFT JOIN {sub_table} b
                 ON {sub_where_sql}
                 AND ST_Intersects({src_4326}, {sub_4326})
             WHERE {src_id} = %s
               AND {src_geom} IS NOT NULL
             GROUP BY {src_id}{src_fields_sql}, {src_geom}",
            sub_id = sub.qid(),
            src_table = src.table,
            sub_table = sub.table,
            src_geom = src.geom("a."),
        );

        let mut conn = ctx.gis(&[&src.cfg, &sub.cfg]).await?;
        let row = conn.fetch_optional(&sql, &concat(&[&params, &[P::from_json(&source_id)]])).await?;
        let Some(row) = row else {
            return fail(format!("Feature not found: {src_name} id={}", py_str(&source_id)));
        };
        let column = |name: &str| row.get(name).cloned().unwrap_or(Value::Null);
        let attributes: JsonMap = row
            .iter()
            .filter(|(key, _)| !METRIC_COLUMNS.contains(&key.as_str()))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();

        Ok(ToolResult::ok(json!({
            "source_layer": src_name,
            "source_id": source_id,
            "subtract_layer": sub_name,
            "original_area_m2": column("original_area_m2"),
            "difference_area_m2": column("difference_area_m2"),
            "subtracted_features": row.get("subtracted_features").cloned().unwrap_or(json!(0)),
            "difference_geom": column("difference_geom"),
            "attributes": attributes,
        })))
    }
}
