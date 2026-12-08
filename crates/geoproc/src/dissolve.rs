//! `spatial.dissolve`: merges the geometries of a layer grouped by a field
//! (`ST_Union(...) GROUP BY field`).

use async_trait::async_trait;
use geoagents_common::gis::{quote_col, P};
use geoagents_common::util::{arg_bool, arg_str, truthy};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult};
use serde_json::{json, Value};

use crate::helpers::{bbox_of, bbox_schema, clamped, concat, fail, filters_arg, push_bbox, raw, FilterSql, Layer};

const ALLOWED_FUNCS: [&str; 4] = ["sum", "avg", "min", "max"];

struct Agg {
    field: String,
    func: String,
    alias: String,
}

/// `(agg.get(key) or "").strip()`.
fn agg_text(agg: &JsonMap, key: &str) -> String {
    agg.get(key).filter(|v| truthy(v)).and_then(Value::as_str).unwrap_or("").trim().to_string()
}

/// Validates the `aggs` argument. `Err` is the error text for the caller.
fn parse_aggs(args: &JsonMap, layer: &Layer) -> anyhow::Result<Result<Vec<Agg>, String>> {
    let items = match args.get("aggs").filter(|v| truthy(v)) {
        None => return Ok(Ok(vec![])),
        Some(Value::Array(items)) => items,
        Some(_) => anyhow::bail!("aggs must be an array"),
    };
    let all_fields = layer.all_fields();
    let mut aggs = Vec::new();
    for item in items {
        let Some(agg) = item.as_object() else {
            return Ok(Err("each agg must be an object".to_string()));
        };
        let field = agg_text(agg, "field");
        let func = agg_text(agg, "func").to_lowercase();
        let mut alias = agg_text(agg, "alias");
        if alias.is_empty() {
            alias = format!("{func}_{field}").trim().to_string();
        }
        if field.is_empty() {
            return Ok(Err("agg field is required".to_string()));
        }
        if !ALLOWED_FUNCS.contains(&func.as_str()) {
            return Ok(Err("agg func must be one of: sum, avg, min, max".to_string()));
        }
        if !all_fields.contains(&field) {
            return Ok(Err(format!("agg field not in layer fields: {field}")));
        }
        aggs.push(Agg { field, func, alias });
    }
    Ok(Ok(aggs))
}

pub struct SpatialDissolveTool;

#[async_trait]
impl Tool for SpatialDissolveTool {
    fn name(&self) -> &'static str {
        "spatial.dissolve"
    }

    fn description(&self) -> &'static str {
        "Merges (dissolves) geometries of a layer grouped by a field, using ST_Union. \
         Returns one feature per unique value of the field with the merged geometry and metrics \
         (count of original features, total area). Ideal for aggregating geometries by \
         category, owner, type or any other classifying attribute."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "layer": {
                    "type": "string",
                    "description": "Layer name (from gis_layers_catalog).",
                },
                "dissolve_field": {
                    "type": "string",
                    "description": "Field to group and merge geometries by (must be in filter_fields).",
                },
                "bbox": bbox_schema("Optional spatial filter (WGS84)."),
                "filters": {
                    "type": "object",
                    "description": "Optional attribute filters. Same format as spatial.query_layer.",
                },
                "aggs": {
                    "type": "array",
                    "description": "Additional aggregations on numeric fields. \
                                    Each entry: {\"field\": \"field_name\", \"func\": \"sum|avg|min|max\", \"alias\": \"result_name\"}.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "field": {"type": "string"},
                            "func": {"type": "string", "enum": ALLOWED_FUNCS},
                            "alias": {"type": "string"},
                        },
                        "required": ["field", "func"],
                    },
                },
                "include_geom": {
                    "type": "boolean",
                    "description": "If true, includes the merged GeoJSON geometry in each group.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of groups to return (1-200, default 50).",
                },
            },
            "required": ["layer", "dissolve_field"],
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
        let dissolve_field = arg_str(args, "dissolve_field");
        if dissolve_field.is_empty() {
            return fail("dissolve_field is required");
        }

        let layer = Layer::new(ctx, cfg);
        if !layer.filter_fields.contains(&dissolve_field) {
            return fail(format!("dissolve_field not allowed: {dissolve_field}"));
        }

        let include_geom = arg_bool(args, "include_geom");
        let limit = clamped(args, "limit", 50, 1, 200);
        let aggs = match parse_aggs(args, &layer)? {
            Ok(aggs) => aggs,
            Err(error) => return fail(error),
        };

        let qgeom = &layer.qgeom;
        let qfield = quote_col(&dissolve_field);
        let geom4326 = layer.geom_4326("");

        let mut where_clauses = vec![format!("{qgeom} IS NOT NULL")];
        let mut params = Vec::new();
        if let Some(bbox) = bbox_of(args.get("bbox"))? {
            push_bbox(qgeom, layer.srid, bbox, &mut where_clauses, &mut params);
        }
        let Some(filters) = filters_arg(args, "filters") else {
            return fail("filters must be an object");
        };
        if let Err(error) = FilterSql::new("", "filter not allowed").skipping_empty_lists().apply(
            &filters,
            &layer.filter_fields,
            &mut where_clauses,
            &mut params,
        ) {
            return fail(error);
        }
        let where_sql = where_clauses.join(" AND ");

        // Grouping field + COUNT + area + optional aggregations + optional geometry.
        let dissolved_geom_expr = format!("ST_Union({geom4326})");
        let mut select_parts = vec![
            qfield.clone(),
            "COUNT(*)::int AS feature_count".to_string(),
            format!("ST_Area({dissolved_geom_expr}::geography)::float AS dissolved_area_m2"),
        ];
        for agg in &aggs {
            select_parts.push(format!(
                "{}({}) AS {}",
                agg.func.to_uppercase(),
                quote_col(&agg.field),
                quote_col(&agg.alias)
            ));
        }
        if include_geom {
            select_parts.push(format!("ST_AsGeoJSON({dissolved_geom_expr}) AS dissolved_geom"));
        }
        let select_sql = select_parts.join(", ");
        let table = &layer.table;

        let count_sql =
            format!("SELECT COUNT(DISTINCT {qfield})::int AS total_groups FROM {table} WHERE {where_sql}");
        let groups_sql = format!(
            "SELECT {select_sql}
             FROM {table}
             WHERE {where_sql}
             GROUP BY {qfield}
             ORDER BY feature_count DESC
             LIMIT %s"
        );

        let mut conn = ctx.gis(&[&layer.cfg]).await?;
        let total_groups = conn.fetch_value(&count_sql, &params).await?;
        let groups = conn.fetch_all(&groups_sql, &concat(&[&params, &[P::Int(limit)]])).await?;

        Ok(ToolResult::ok(json!({
            "layer": layer_name,
            "dissolve_field": dissolve_field,
            "bbox": raw(args, "bbox"),
            "filters": filters,
            "total_groups": total_groups,
            "dissolved_features": groups,
            "include_geom": include_geom,
            "limit": limit,
        })))
    }
}
