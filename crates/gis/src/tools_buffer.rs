//! `spatial.buffer`: features of a layer within a radius of a source
//! geometry, closest first.
//!
//! Unlike `spatial.nearby` (a point only), the source can also be a feature
//! of another layer (`source_layer` + `source_id`), so it works around lines
//! and polygons.

use anyhow::Result;
use async_trait::async_trait;
use geoagents_common::gis::{geom_to_4326, get_layer_srid, layer_geom_col, layer_id_col, quote_col};
use geoagents_common::util::{arg_bool, arg_f64, arg_i64, arg_str, str_list, truthy};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult, P};
use serde_json::{json, Value};

use crate::support::{
    bbox_json, bbox_schema, centroid_sql, drop_unsupported_filters, filter_fields, filters_arg, first_disallowed,
    metrics_sql, point_schema, push_filter_clauses, py_str, required_f64, rows_json, select_fields_sql,
    truncate_geojson, Bbox,
};

pub struct SpatialBufferTool;

fn described(mut schema: Value, description: &str) -> Value {
    if let Some(obj) = schema.as_object_mut() {
        obj.shift_insert(1, "description".to_string(), Value::String(description.to_string()));
    }
    schema
}

#[async_trait]
impl Tool for SpatialBufferTool {
    fn name(&self) -> &'static str {
        "spatial.buffer"
    }

    fn description(&self) -> &'static str {
        "Finds features of a layer (target_layer) within a radius buffer_m \
         around a source geometry. The source can be an explicit point \
         (source_point) or a feature of another layer (source_layer + source_id), which \
         allows buffers around lines and polygons. More powerful than spatial.nearby for \
         non-point source geometries."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "target_layer": {
                    "type": "string",
                    "description": "Layer in which to search for features inside the buffer.",
                },
                "buffer_m": {
                    "type": "number",
                    "description": "Buffer radius in meters.",
                },
                "source_point": described(
                    point_schema(),
                    "Source point (WGS84). Use when the source is an explicit point.",
                ),
                "source_layer": {
                    "type": "string",
                    "description": "Layer of the source feature. Use together with source_id.",
                },
                "source_id": {
                    "description": "ID of the source feature in source_layer (integer or string).",
                },
                "bbox": described(bbox_schema(), "Optional additional spatial filter (WGS84)."),
                "filters": {
                    "type": "object",
                    "description": "Optional attribute filters on target_layer.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of features to return (1-200, default 50).",
                },
                "include_geom": {
                    "type": "boolean",
                    "description": "Include the GeoJSON geometry of each feature.",
                },
            },
            "required": ["target_layer", "buffer_m"],
        })
    }

    async fn invoke(&self, ctx: &Ctx, args: &JsonMap) -> Result<ToolResult> {
        // ── Target layer ───────────────────────────────────────────────────
        let target_name = arg_str(args, "target_layer");
        if target_name.is_empty() {
            return Ok(ToolResult::err("target_layer is required"));
        }
        let Some(target_layer) = ctx.layer_cfg(&target_name) else {
            return Ok(ToolResult::err(format!("Unknown layer: {target_name}")));
        };

        let buffer_m = arg_f64(args, "buffer_m", 0.0).clamp(0.1, 100_000.0);
        let limit = arg_i64(args, "limit", 50).clamp(1, 200);
        let include_geom = arg_bool(args, "include_geom");
        let filters = match filters_arg(args, "filters") {
            Ok(filters) => filters,
            Err(error) => return Ok(ToolResult::err(error)),
        };

        // ── Source ─────────────────────────────────────────────────────────
        let source_point = args.get("source_point").filter(|v| truthy(v));
        let source_layer_name = arg_str(args, "source_layer");
        let source_id = args.get("source_id").filter(|v| !v.is_null());

        if source_point.is_none() && (source_layer_name.is_empty() || source_id.is_none()) {
            return Ok(ToolResult::err("Provide either source_point or both source_layer and source_id"));
        }

        // ── Target config ──────────────────────────────────────────────────
        let t_table = ctx.qualified_table(&target_layer);
        let t_srid = get_layer_srid(&target_layer);
        let t_id_col = layer_id_col(&target_layer);
        let t_fields = str_list(target_layer.get("fields"));
        let mut allowed = filter_fields(&target_layer);
        allowed.insert(t_id_col.to_string());

        let t_qgeom = quote_col(layer_geom_col(&target_layer));
        let t_geom4326 = geom_to_4326(&t_qgeom, t_srid);

        let filters = drop_unsupported_filters(&filters);
        if let Some(key) = first_disallowed(&filters, &allowed) {
            return Ok(ToolResult::err(format!("filter not allowed: {key}")));
        }

        // ── Source geometry ────────────────────────────────────────────────
        let mut cte_sql = String::new();
        let mut cte_params: Vec<P> = Vec::new();
        let mut src_layer: Option<Value> = None;
        let src_geog_expr;
        let src_geog_params: Vec<P>;
        let source_info;

        if let Some(point) = source_point {
            let lon = required_f64(point, "lon")?;
            let lat = required_f64(point, "lat")?;
            src_geog_expr = "ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography".to_string();
            src_geog_params = vec![P::Float(lon), P::Float(lat)];
            source_info = json!({"type": "point", "lon": lon, "lat": lat});
        } else {
            let Some(layer) = ctx.layer_cfg(&source_layer_name) else {
                return Ok(ToolResult::err(format!("Unknown source_layer: {source_layer_name}")));
            };
            let source_id = source_id.expect("checked above");
            let s_srid = get_layer_srid(&layer);
            let s_geom4326 = geom_to_4326(&quote_col(layer_geom_col(&layer)), s_srid);

            // A CTE, so the subquery is not repeated in WHERE and in SELECT.
            cte_sql = format!(
                "WITH _src AS (SELECT {s_geom4326}::geography AS geog FROM {} WHERE {} = %s)",
                ctx.qualified_table(&layer),
                quote_col(layer_id_col(&layer)),
            );
            // An integer id goes as text, so it also matches a varchar column.
            let is_int = source_id.is_boolean() || source_id.is_i64() || source_id.is_u64();
            cte_params = vec![if is_int { P::Text(py_str(source_id)) } else { P::from_json(source_id) }];
            src_geog_expr = "(SELECT geog FROM _src)".to_string();
            src_geog_params = vec![];
            source_info = json!({"type": "layer_element", "layer": source_layer_name, "id": source_id});
            src_layer = Some(layer);
        }

        // ── WHERE ──────────────────────────────────────────────────────────
        let mut where_clauses = vec![
            format!("{t_qgeom} IS NOT NULL"),
            format!("ST_DWithin({t_geom4326}::geography, {src_geog_expr}, %s)"),
        ];
        let mut where_params = src_geog_params.clone();
        where_params.push(P::Float(buffer_m));

        let bbox = Bbox::optional(args)?;
        if let Some(bbox) = &bbox {
            where_clauses.push(format!(
                "ST_Intersects({t_qgeom}, ST_Transform(ST_MakeEnvelope(%s, %s, %s, %s, 4326), {t_srid}))"
            ));
            where_params.extend(bbox.params());
        }

        push_filter_clauses(&filters, "", true, &mut where_clauses, &mut where_params);
        let where_sql = where_clauses.join(" AND ");

        // ── SELECT ─────────────────────────────────────────────────────────
        let geom_sql =
            if include_geom { format!(", ST_AsGeoJSON({t_geom4326}) AS geom_geojson") } else { String::new() };

        let count_sql = format!("{cte_sql} SELECT COUNT(*)::int FROM {t_table} WHERE {where_sql}");
        let items_sql = format!(
            "{cte_sql} SELECT {fields}, {centroid}, {metrics}, \
             ST_Distance({t_geom4326}::geography, {src_geog_expr})::float AS distance_m {geom_sql} \
             FROM {t_table} WHERE {where_sql} ORDER BY distance_m ASC LIMIT %s",
            fields = select_fields_sql(t_id_col, &t_fields),
            centroid = centroid_sql(&t_geom4326),
            metrics = metrics_sql(&t_qgeom, &t_geom4326),
        );

        let mut layers: Vec<&Value> = vec![&target_layer];
        layers.extend(src_layer.as_ref());
        let mut conn = ctx.gis(&layers).await?;

        let mut count_params = cte_params.clone();
        count_params.extend(where_params.iter().cloned());
        let count_total = conn.fetch_value(&count_sql, &count_params).await?;

        // Without a CTE the source point is repeated for the distance column.
        let mut items_params = cte_params;
        items_params.extend(src_geog_params);
        items_params.extend(where_params);
        items_params.push(P::Int(limit));
        let mut items = conn.fetch_all(&items_sql, &items_params).await?;
        drop(conn);

        if include_geom {
            truncate_geojson(&mut items, "geom_geojson");
        }

        Ok(ToolResult::ok(json!({
            "target_layer": target_name,
            "source": source_info,
            "buffer_m": buffer_m,
            "bbox": bbox_json(bbox.as_ref()),
            "filters": filters,
            "count_total": count_total,
            "limit": limit,
            "items": rows_json(items),
            "include_geom": include_geom,
        })))
    }
}
