//! `spatial.summary`: per-layer count, geometry types and a sample of the
//! features inside a bbox.

use std::collections::HashSet;

use anyhow::{anyhow, Result};
use async_trait::async_trait;
use geoagents_common::gis::{
    bbox_in_layer_srid, geom_to_4326, get_layer_srid, layer_geom_col, layer_id_col, quote_col,
};
use geoagents_common::util::{arg_bool, arg_i64, str_list, truthy};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult, P};
use serde_json::{json, Value};

use crate::support::{
    bbox_schema, centroid_sql, geom_geojson_sql, metrics_sql, py_float, py_str, rows_json, select_fields_sql,
    truncate_geojson, Bbox,
};

pub struct SpatialSummaryTool;

#[async_trait]
impl Tool for SpatialSummaryTool {
    fn name(&self) -> &'static str {
        "spatial.summary"
    }

    fn description(&self) -> &'static str {
        "Spatial summary by layer (AGENTS_GIS_LAYERS) for a bbox in EPSG:4326."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "bbox": bbox_schema(),
                "zoom": {"type": "integer"},
                "per_layer_limit": {"type": "integer"},
                "layers": {"type": "array"},
                "random_sample": {"type": "boolean"},
                "include_geom": {"type": "boolean"},
                "simplify_meters": {"type": "number"},
            },
            "required": ["bbox"],
        })
    }

    async fn invoke(&self, ctx: &Ctx, args: &JsonMap) -> Result<ToolResult> {
        let bbox_arg = args.get("bbox").ok_or_else(|| anyhow!("'bbox'"))?;
        let zoom = args.get("zoom").cloned().unwrap_or(Value::Null);
        let per_layer_limit = arg_i64(args, "per_layer_limit", 10).clamp(1, 50);

        let random_sample = arg_bool(args, "random_sample");
        let include_geom = arg_bool(args, "include_geom");
        let simplify_meters = match args.get("simplify_meters") {
            None | Some(Value::Null) => 0.0,
            Some(value) => py_float(value)?,
        }
        .clamp(0.0, 50.0);

        let mut layers_cfg = ctx.gis_layers();
        if layers_cfg.is_empty() {
            return Ok(ToolResult::err("No hay capas GIS configuradas para este agente"));
        }

        // Filter by layer name, when asked.
        if let Some(requested) = args.get("layers").filter(|v| truthy(v)).and_then(Value::as_array) {
            let requested: HashSet<String> = requested.iter().map(py_str).collect();
            layers_cfg.retain(|layer| {
                layer.get("name").and_then(Value::as_str).is_some_and(|name| requested.contains(name))
            });
        }
        if layers_cfg.is_empty() {
            return Ok(ToolResult::err("No matching layers (check args.layers)"));
        }

        let bbox = Bbox::parse(bbox_arg)?;
        let order_sql = if random_sample { "ORDER BY random()" } else { "" };

        let mut out_layers = Vec::with_capacity(layers_cfg.len());
        for layer in &layers_cfg {
            let mut conn = ctx.gis(&[layer]).await?;
            let table = ctx.qualified_table(layer);
            let qgeom = quote_col(layer_geom_col(layer));
            let srid = get_layer_srid(layer);
            let fields = str_list(layer.get("fields"));

            // The spatial filter compares in the SRID of the layer; outputs go in 4326.
            let envelope_sql = bbox_in_layer_srid(srid);
            let geom4326 = geom_to_4326(&qgeom, srid);
            let where_sql = format!("{qgeom} IS NOT NULL AND ST_Intersects({qgeom}, {envelope_sql})");

            let count = conn
                .fetch_value(&format!("SELECT COUNT(*)::int AS count FROM {table} WHERE {where_sql}"), &bbox.params())
                .await?;

            let geom_types = conn
                .fetch_all(
                    &format!(
                        "SELECT GeometryType({qgeom}) AS geom_type, COUNT(*)::int AS n \
                         FROM {table} WHERE {where_sql} \
                         GROUP BY GeometryType({qgeom}) ORDER BY n DESC LIMIT 10"
                    ),
                    &bbox.params(),
                )
                .await?;

            let (geojson_sql, mut params) = geom_geojson_sql(include_geom, simplify_meters, &qgeom, &geom4326);
            let sample_sql = format!(
                "SELECT {fields}, {centroid}, {metrics} {geojson_sql} \
                 FROM {table} WHERE {where_sql} {order_sql} LIMIT %s",
                fields = select_fields_sql(layer_id_col(layer), &fields),
                centroid = centroid_sql(&geom4326),
                metrics = metrics_sql(&qgeom, &geom4326),
            );
            // The simplification tolerance comes before the envelope in the SQL.
            params.extend(bbox.params());
            params.push(P::Int(per_layer_limit));

            let mut samples = conn.fetch_all(&sample_sql, &params).await?;
            if include_geom {
                truncate_geojson(&mut samples, "geom_geojson");
            }

            out_layers.push(json!({
                "name": layer.get("name").cloned().unwrap_or_else(|| Value::String(table.clone())),
                "table": table,
                "count": count,
                "geom_types": rows_json(geom_types),
                "samples": rows_json(samples),
            }));
        }

        Ok(ToolResult::ok(json!({
            "bbox": bbox.to_json(),
            "zoom": zoom,
            "per_layer_limit": per_layer_limit,
            "random_sample": random_sample,
            "include_geom": include_geom,
            "simplify_meters": simplify_meters,
            "layers": out_layers,
        })))
    }
}
