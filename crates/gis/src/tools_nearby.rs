//! `spatial.nearby`: features of a layer within a radius of a point.

use anyhow::Result;
use async_trait::async_trait;
use geoagents_common::gis::{
    geom_to_4326, get_layer_srid, layer_geom_col, layer_id_col, quote_col, radius_bbox_prefilter,
};
use geoagents_common::util::{arg_bool, arg_f64, arg_i64, arg_str, str_list, truthy};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult, P};
use serde_json::{json, Value};

use crate::support::{
    centroid_sql, filter_fields, filters_arg, first_disallowed, geom_geojson_sql, is_scalar, metrics_sql,
    point_schema, py_float, rows_json, select_fields_sql, truncate_geojson,
};

pub struct SpatialNearbyTool;

#[async_trait]
impl Tool for SpatialNearbyTool {
    fn name(&self) -> &'static str {
        "spatial.nearby"
    }

    fn description(&self) -> &'static str {
        "Finds features near a point (lon/lat) in a configured layer, with a radius in meters."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "layer": {"type": "string"},
                "point": point_schema(),
                "radius_m": {"type": "number"},
                "limit": {"type": "integer"},
                "offset": {"type": "integer"},
                "include_geom": {"type": "boolean"},
                "simplify_meters": {"type": "number"},
                "filters": {"type": "object"},
            },
            "required": ["layer", "point", "radius_m"],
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

        let point = args.get("point").filter(|v| truthy(v));
        let coord = |key: &str| py_float(point.and_then(|p| p.get(key)).unwrap_or(&Value::Null));
        let lon = coord("lon")?;
        let lat = coord("lat")?;

        let radius_m = arg_f64(args, "radius_m", 0.0).clamp(0.0, 50_000.0);
        let limit = arg_i64(args, "limit", 50).clamp(1, 200);
        let offset = arg_i64(args, "offset", 0).max(0);
        let include_geom = arg_bool(args, "include_geom");
        let simplify_meters = arg_f64(args, "simplify_meters", 0.0).clamp(0.0, 50.0);

        let filters = match filters_arg(args, "filters") {
            Ok(filters) => filters,
            Err(error) => return Ok(ToolResult::err(error)),
        };

        let table = ctx.qualified_table(&layer);
        let srid = get_layer_srid(&layer);
        let fields = str_list(layer.get("fields"));

        if let Some(key) = first_disallowed(&filters, &filter_fields(&layer)) {
            return Ok(ToolResult::err(format!("filter not allowed: {key}")));
        }

        let qgeom = quote_col(layer_geom_col(&layer));
        let geom4326 = geom_to_4326(&qgeom, srid);
        // Distances in metres: geography of the layer geometry (in 4326)
        // against the geography of the point.
        let pt_geog_sql = "ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography";

        let mut where_clauses = vec![format!("{qgeom} IS NOT NULL")];
        let mut where_params: Vec<P> = Vec::new();

        // ST_DWithin over ST_Transform(...)::geography cannot use the spatial
        // index of the column and scans the whole table. A box prefilter in
        // the SRID of the layer does use it, and leaves the geodesic
        // computation for the candidates only.
        let (prefilter_sql, prefilter_params) = radius_bbox_prefilter(&qgeom, srid, lon, lat, radius_m);
        if !prefilter_sql.is_empty() {
            where_clauses.push(prefilter_sql);
            where_params.extend(prefilter_params);
        }

        where_clauses.push(format!("ST_DWithin({geom4326}::geography, {pt_geog_sql}, %s)"));
        where_params.extend([P::Float(lon), P::Float(lat), P::Float(radius_m)]);

        for (key, value) in &filters {
            if !is_scalar(value) {
                return Ok(ToolResult::err(format!("filter value for '{key}' must be a scalar")));
            }
            where_clauses.push(format!("{} = %s", quote_col(key)));
            where_params.push(P::from_json(value));
        }

        let where_sql = where_clauses.join(" AND ");
        let count_sql = format!("SELECT COUNT(*)::int AS count FROM {table} WHERE {where_sql}");

        let (geojson_sql, geom_params) = geom_geojson_sql(include_geom, simplify_meters, &qgeom, &geom4326);
        let items_sql = format!(
            "SELECT {fields}, {centroid}, {metrics}, \
             ST_Distance({geom4326}::geography, {pt_geog_sql})::float AS distance_m {geojson_sql} \
             FROM {table} WHERE {where_sql} ORDER BY distance_m ASC LIMIT %s OFFSET %s",
            fields = select_fields_sql(layer_id_col(&layer), &fields),
            centroid = centroid_sql(&geom4326),
            metrics = metrics_sql(&qgeom, &geom4326),
        );

        let mut conn = ctx.gis(&[&layer]).await?;
        let count_total = conn.fetch_value(&count_sql, &where_params).await?;

        // Parameter order of the items query: distance (lon, lat), geometry
        // simplification, WHERE, limit and offset.
        let mut items_params = vec![P::Float(lon), P::Float(lat)];
        items_params.extend(geom_params);
        items_params.extend(where_params);
        items_params.push(P::Int(limit));
        items_params.push(P::Int(offset));
        let mut items = conn.fetch_all(&items_sql, &items_params).await?;
        drop(conn);

        if include_geom {
            truncate_geojson(&mut items, "geom_geojson");
        }

        Ok(ToolResult::ok(json!({
            "layer": layer_name,
            "point": {"lon": lon, "lat": lat},
            "radius_m": radius_m,
            "filters": filters,
            "limit": limit,
            "offset": offset,
            "count_total": count_total,
            "items": rows_json(items),
            "include_geom": include_geom,
            "simplify_meters": simplify_meters,
        })))
    }
}
