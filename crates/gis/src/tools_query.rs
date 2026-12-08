//! `spatial.query_layer`: features of a layer by attribute filters and/or bbox.

use anyhow::Result;
use async_trait::async_trait;
use geoagents_common::gis::{
    bbox_in_layer_srid, geom_to_4326, get_layer_srid, layer_geom_col, layer_id_col, quote_col,
};
use geoagents_common::util::{arg_bool, arg_f64, arg_i64, arg_str, str_list};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult, P};
use serde_json::{json, Value};

use crate::support::{
    bbox_json, bbox_schema, centroid_sql, drop_unsupported_filters, filter_fields, filters_arg, first_disallowed,
    geom_geojson_sql, is_scalar, metrics_sql, push_filter_clauses, rows_json, select_fields_sql, truncate_geojson,
    Bbox,
};

pub struct SpatialQueryLayerTool;

#[async_trait]
impl Tool for SpatialQueryLayerTool {
    fn name(&self) -> &'static str {
        "spatial.query_layer"
    }

    fn description(&self) -> &'static str {
        "Queries a specific layer (AGENTS_GIS_LAYERS) with attribute filters and/or a spatial bbox. \
         bbox is optional: omit it when searching by id or attribute with no spatial restriction."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "layer": {"type": "string"},
                "bbox": bbox_schema(),
                "limit": {"type": "integer"},
                "offset": {"type": "integer"},
                "random_sample": {"type": "boolean"},
                "include_geom": {"type": "boolean"},
                "simplify_meters": {"type": "number"},
                "filters": {"type": "object"},
            },
            "required": ["layer"],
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

        let bbox = Bbox::optional(args)?;
        let limit = arg_i64(args, "limit", 50).clamp(1, 200);
        let offset = arg_i64(args, "offset", 0).max(0);
        let random_sample = arg_bool(args, "random_sample");
        let include_geom = arg_bool(args, "include_geom");
        let simplify_meters = arg_f64(args, "simplify_meters", 0.0).clamp(0.0, 50.0);

        let mut filters = match filters_arg(args, "filters") {
            Ok(filters) => filters,
            Err(error) => return Ok(ToolResult::err(error)),
        };

        let table = ctx.qualified_table(&layer);
        let srid = get_layer_srid(&layer);
        let id_col = layer_id_col(&layer);
        let fields = str_list(layer.get("fields"));
        // The id column can always be filtered on.
        let mut allowed = filter_fields(&layer);
        allowed.insert(id_col.to_string());

        // The LLM uses a "fields" key to choose columns, not to filter: it is
        // not a column of the table, so it is ignored.
        filters.shift_remove("fields");
        let filters = drop_unsupported_filters(&filters);

        if let Some(key) = first_disallowed(&filters, &allowed) {
            return Ok(ToolResult::err(format!("filter not allowed: {key}")));
        }

        let qgeom = quote_col(layer_geom_col(&layer));
        let geom4326 = geom_to_4326(&qgeom, srid);
        let mut where_clauses = vec![format!("{qgeom} IS NOT NULL")];
        let mut params: Vec<P> = Vec::new();

        if let Some(bbox) = &bbox {
            where_clauses.push(format!("ST_Intersects({qgeom}, {})", bbox_in_layer_srid(srid)));
            params.extend(bbox.params());
        }

        for (key, value) in &filters {
            if let Value::Array(items) = value {
                if !items.iter().all(is_scalar) {
                    return Ok(ToolResult::err(format!("filter list values for '{key}' must be scalars")));
                }
            }
        }
        push_filter_clauses(&filters, "", false, &mut where_clauses, &mut params);

        let where_sql = where_clauses.join(" AND ");
        let order_sql = if random_sample { "ORDER BY random()" } else { "" };

        // Total without limit/offset.
        let count_sql = format!("SELECT COUNT(*)::int AS count FROM {table} WHERE {where_sql}");

        let (geojson_sql, geom_params) = geom_geojson_sql(include_geom, simplify_meters, &qgeom, &geom4326);
        let items_sql = format!(
            "SELECT {fields}, {centroid}, {metrics} {geojson_sql} \
             FROM {table} WHERE {where_sql} {order_sql} LIMIT %s OFFSET %s",
            fields = select_fields_sql(id_col, &fields),
            centroid = centroid_sql(&geom4326),
            metrics = metrics_sql(&qgeom, &geom4326),
        );

        let mut conn = ctx.gis(&[&layer]).await?;
        let count_total = conn.fetch_value(&count_sql, &params).await?;

        let mut items_params = geom_params;
        items_params.extend(params);
        items_params.push(P::Int(limit));
        items_params.push(P::Int(offset));
        let mut items = conn.fetch_all(&items_sql, &items_params).await?;
        drop(conn);

        if include_geom {
            truncate_geojson(&mut items, "geom_geojson");
        }

        Ok(ToolResult::ok(json!({
            "layer": layer_name,
            "bbox": bbox_json(bbox.as_ref()),
            "filters": filters,
            "limit": limit,
            "offset": offset,
            "count_total": count_total,
            "items": rows_json(items),
            "include_geom": include_geom,
            "simplify_meters": simplify_meters,
            "random_sample": random_sample,
        })))
    }
}
