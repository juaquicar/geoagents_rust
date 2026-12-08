//! `spatial.aggregate`: groups the features of a layer by one or more fields
//! and computes per-group metrics (COUNT, SUM, AVG, MIN, MAX), like a SQL
//! GROUP BY.

use std::collections::HashSet;

use anyhow::Result;
use async_trait::async_trait;
use geoagents_common::gis::{bbox_in_layer_srid, get_layer_srid, layer_geom_col, layer_id_col, quote_col};
use geoagents_common::util::{arg_i64, arg_str, str_list, truthy};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult, P};
use serde_json::{json, Value};

use crate::support::{
    bbox_json, bbox_schema, drop_unsupported_filters, filter_fields, first_disallowed, push_filter_clauses, py_str,
    rows_json, Bbox,
};

/// Aggregations besides COUNT(*), which every group gets.
const AGG_FUNCS: [&str; 4] = ["sum", "avg", "min", "max"];

struct Agg {
    field: String,
    func: String,
    alias: String,
}

/// `(agg.get(key) or "").strip()`.
fn agg_str(agg: &JsonMap, key: &str) -> String {
    match agg.get(key).filter(|v| truthy(v)) {
        Some(value) => py_str(value).trim().to_string(),
        None => String::new(),
    }
}

pub struct SpatialAggregateTool;

#[async_trait]
impl Tool for SpatialAggregateTool {
    fn name(&self) -> &'static str {
        "spatial.aggregate"
    }

    fn description(&self) -> &'static str {
        "Groups features of a GIS layer by one or more fields and computes per-group metrics \
         (COUNT, SUM, AVG, MIN, MAX). Ideal for inventories, counts by type/category \
         and statistical analysis without downloading every record."
    }

    fn input_schema(&self) -> Value {
        let mut bbox = bbox_schema();
        if let Some(obj) = bbox.as_object_mut() {
            obj.shift_insert(1, "description".to_string(), json!("Optional spatial filter (WGS84)."));
        }
        json!({
            "type": "object",
            "properties": {
                "layer": {
                    "type": "string",
                    "description": "Layer name (from gis_layers_catalog).",
                },
                "group_by": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of fields to group by (must be in filter_fields). Maximum 4 fields.",
                },
                "aggs": {
                    "type": "array",
                    "description": "Aggregations in addition to COUNT(*). Each entry: \
                                    {\"field\": \"field_name\", \"func\": \"sum|avg|min|max\", \"alias\": \"result_name\"}.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "field": {"type": "string"},
                            "func": {"type": "string", "enum": AGG_FUNCS},
                            "alias": {"type": "string"},
                        },
                        "required": ["field", "func"],
                    },
                },
                "bbox": bbox,
                "filters": {
                    "type": "object",
                    "description": "Optional attribute filters. Same format as spatial.query_layer: \
                                    {\"field\": value} or {\"field\": [v1, v2]}.",
                },
                "order_by": {
                    "type": "string",
                    "enum": ["count_desc", "count_asc", "group_asc"],
                    "description": "Ordering: count_desc (most frequent first, default), \
                                    count_asc (least frequent first), group_asc (alphabetical order of the group).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of groups to return (1-200, default 50).",
                },
            },
            "required": ["layer", "group_by"],
        })
    }

    async fn invoke(&self, ctx: &Ctx, args: &JsonMap) -> Result<ToolResult> {
        let layer_name = arg_str(args, "layer");
        if layer_name.is_empty() {
            return Ok(ToolResult::err("layer is required"));
        }
        let Some(layer) = ctx.layer_cfg(&layer_name) else {
            return Ok(ToolResult::err(format!("Unknown layer: {layer_name}")));
        };

        let group_by = match args.get("group_by") {
            Some(Value::Array(items)) if !items.is_empty() => items.clone(),
            _ => return Ok(ToolResult::err("group_by must be a non-empty list of field names")),
        };
        if group_by.len() > 4 {
            return Ok(ToolResult::err("group_by supports at most 4 fields"));
        }

        let aggs_raw: &[Value] = args.get("aggs").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]);
        let order_by = match args.get("order_by").filter(|v| truthy(v)) {
            Some(value) => py_str(value).trim().to_string(),
            None => "count_desc".to_string(),
        };
        let limit = arg_i64(args, "limit", 50).clamp(1, 200);

        // ── Field validation ───────────────────────────────────────────────
        let mut allowed = filter_fields(&layer);
        let all_fields: HashSet<String> =
            str_list(layer.get("fields")).into_iter().chain(allowed.iter().cloned()).collect();
        allowed.insert(layer_id_col(&layer).to_string());

        let mut group_cols = Vec::with_capacity(group_by.len());
        for field in &group_by {
            match field.as_str().filter(|name| allowed.contains(*name)) {
                Some(name) => group_cols.push(quote_col(name)),
                None => return Ok(ToolResult::err(format!("group_by field not allowed: {}", py_str(field)))),
            }
        }

        let mut aggs: Vec<Agg> = Vec::with_capacity(aggs_raw.len());
        for agg in aggs_raw {
            let Some(agg) = agg.as_object() else {
                return Ok(ToolResult::err("each agg must be an object"));
            };
            let field = agg_str(agg, "field");
            let func = agg_str(agg, "func").to_lowercase();
            let mut alias = agg_str(agg, "alias");
            if alias.is_empty() {
                alias = format!("{func}_{field}").trim().to_string();
            }

            if field.is_empty() {
                return Ok(ToolResult::err("agg field is required"));
            }
            if !AGG_FUNCS.contains(&func.as_str()) {
                return Ok(ToolResult::err("agg func must be one of: sum, avg, min, max"));
            }
            if !all_fields.contains(&field) {
                return Ok(ToolResult::err(format!("agg field not in layer fields: {field}")));
            }
            aggs.push(Agg { field, func, alias });
        }

        // ── WHERE ──────────────────────────────────────────────────────────
        let srid = get_layer_srid(&layer);
        let table = ctx.qualified_table(&layer);
        let qgeom = quote_col(layer_geom_col(&layer));

        let mut where_clauses = vec![format!("{qgeom} IS NOT NULL")];
        let mut params: Vec<P> = Vec::new();

        let bbox = Bbox::optional(args)?;
        if let Some(bbox) = &bbox {
            where_clauses.push(format!("ST_Intersects({qgeom}, {})", bbox_in_layer_srid(srid)));
            params.extend(bbox.params());
        }

        let filters = match args.get("filters").filter(|v| truthy(v)) {
            None => JsonMap::new(),
            Some(Value::Object(map)) => drop_unsupported_filters(map),
            Some(_) => return Ok(ToolResult::err("filters must be an object")),
        };
        if let Some(key) = first_disallowed(&filters, &allowed) {
            return Ok(ToolResult::err(format!("filter not allowed: {key}")));
        }
        push_filter_clauses(&filters, "", true, &mut where_clauses, &mut params);
        let where_sql = where_clauses.join(" AND ");

        // ── SELECT ─────────────────────────────────────────────────────────
        let group_cols_sql = group_cols.join(", ");
        let mut select_parts = vec![group_cols_sql.clone(), "COUNT(*)::int AS count".to_string()];
        for agg in &aggs {
            select_parts.push(format!(
                "{}({}) AS {}",
                agg.func.to_uppercase(),
                quote_col(&agg.field),
                quote_col(&agg.alias)
            ));
        }

        let order_sql = match order_by.as_str() {
            "count_asc" => "ORDER BY count ASC".to_string(),
            "group_asc" => format!("ORDER BY {group_cols_sql} ASC"),
            _ => "ORDER BY count DESC".to_string(),
        };

        // Total number of groups, without the limit.
        let count_groups_sql = format!(
            "SELECT COUNT(*) FROM (SELECT {group_cols_sql} FROM {table} WHERE {where_sql} \
             GROUP BY {group_cols_sql}) _g"
        );
        let groups_sql = format!(
            "SELECT {} FROM {table} WHERE {where_sql} GROUP BY {group_cols_sql} {order_sql} LIMIT %s",
            select_parts.join(", ")
        );

        let mut conn = ctx.gis(&[&layer]).await?;
        let total_groups = conn.fetch_value(&count_groups_sql, &params).await?;
        params.push(P::Int(limit));
        let groups = conn.fetch_all(&groups_sql, &params).await?;
        drop(conn);

        let aggs_json: Vec<Value> = aggs
            .iter()
            .map(|a| json!({"field": a.field, "func": a.func, "alias": a.alias}))
            .collect();

        Ok(ToolResult::ok(json!({
            "layer": layer_name,
            "group_by": group_by,
            "aggs": aggs_json,
            "bbox": bbox_json(bbox.as_ref()),
            "filters": filters,
            "total_groups": total_groups,
            "groups": rows_json(groups),
            "limit": limit,
            "order_by": order_by,
        })))
    }
}
