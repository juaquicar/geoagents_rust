//! Network tools over a line layer: `spatial.network_trace`,
//! `spatial.route_cost` and `spatial.network_service_area`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::Result;
use async_trait::async_trait;
use geoagents_common::gis::{
    bbox_in_layer_srid, geom_to_4326, get_layer_srid, layer_geom_col, layer_id_col, quote_col,
};
use geoagents_common::util::{arg_bool, arg_f64, arg_str, num, str_list, to_sorted_json, truthy};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult, P};
use once_cell::sync::Lazy;
use serde_json::{json, Value};

use crate::network::{
    build_network_graph, compute_service_area, mapping_json, parse_route_cost_options, shortest_path, Edge,
    NetworkGraph, RouteCostOptions,
};
use crate::support::{bbox_schema, point_schema, py_float, py_str, truncate_geojson_text, Bbox};

/// Polygons whose boundaries are read as network segments, at most.
const MAX_BOUNDARY_POLYGONS: i64 = 300;

// ── Segment rows ───────────────────────────────────────────────────────────

/// Sum of floats as Python's `sum()` does it since 3.12 (Neumaier
/// compensated summation), so totals match to the last digit.
fn py_sum(values: impl Iterator<Item = f64>) -> f64 {
    let (mut total, mut compensation) = (0.0_f64, 0.0_f64);
    for value in values {
        let next = total + value;
        if total.abs() >= value.abs() {
            compensation += (total - next) + value;
        } else {
            compensation += (value - next) + total;
        }
        total = next;
    }
    if compensation != 0.0 && compensation.is_finite() {
        total += compensation;
    }
    total
}

/// The arguments of the request are wrong: the tool answers with a failed
/// result instead of an error.
#[derive(Debug)]
pub struct InvalidArgs(pub String);

impl std::fmt::Display for InvalidArgs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for InvalidArgs {}

/// `geom IS NOT NULL [AND ST_Intersects(geom, bbox)]` and its parameters.
fn bbox_clause(args: &JsonMap, geom_col: &str, srid: i64) -> Result<(String, Vec<P>)> {
    let qgeom = quote_col(geom_col);
    let mut where_clauses = vec![format!("{qgeom} IS NOT NULL")];
    let mut where_params = Vec::new();

    if let Some(bbox) = args.get("bbox").filter(|v| truthy(v)) {
        let complete = ["west", "south", "east", "north"].iter().all(|key| bbox.get(*key).is_some());
        if !complete {
            return Err(InvalidArgs("bbox must contain west/south/east/north".to_string()).into());
        }
        where_clauses.push(format!("ST_Intersects({qgeom}, {})", bbox_in_layer_srid(srid)));
        where_params = Bbox::parse(bbox)?.params();
    }
    Ok((where_clauses.join(" AND "), where_params))
}

/// For polygon layers: every edge of the exterior rings as a network segment.
/// Each pair of consecutive vertices is a segment with its own endpoints in WGS84.
async fn fetch_polygon_boundary_edges(
    ctx: &Ctx,
    layer: &Value,
    args: &JsonMap,
    include_geom: bool,
) -> Result<Vec<JsonMap>> {
    let table = ctx.qualified_table(layer);
    let geom_col = layer_geom_col(layer);
    let srid = get_layer_srid(layer);
    let qgeom = quote_col(geom_col);
    let qid = quote_col(layer_id_col(layer));
    let geom_4326_expr = geom_to_4326(&qgeom, srid);

    let (where_sql, mut params) = bbox_clause(args, geom_col, srid)?;

    let geom_geojson_sql = if include_geom {
        ", ST_AsGeoJSON(ST_MakeLine(ST_PointN(rings.ring, gs2.seg_n), \
           ST_PointN(rings.ring, gs2.seg_n + 1))) AS geom_geojson"
    } else {
        ""
    };

    let sql = format!(
        "SELECT \
            (rings.src_id::text || '_' || rings.poly_n::text || '_' || gs2.seg_n::text) AS id, \
            NULL::text AS name, \
            NULL::text AS segment_type, \
            ST_X(ST_PointN(rings.ring, gs2.seg_n))::float AS start_lon, \
            ST_Y(ST_PointN(rings.ring, gs2.seg_n))::float AS start_lat, \
            ST_X(ST_PointN(rings.ring, gs2.seg_n + 1))::float AS end_lon, \
            ST_Y(ST_PointN(rings.ring, gs2.seg_n + 1))::float AS end_lat, \
            ST_Length(ST_MakeLine(ST_PointN(rings.ring, gs2.seg_n), \
                                  ST_PointN(rings.ring, gs2.seg_n + 1))::geography)::float AS length_m \
            {geom_geojson_sql} \
         FROM ( \
            SELECT {qid} AS src_id, gs1.poly_n, \
                   ST_ExteriorRing(ST_GeometryN({geom_4326_expr}, gs1.poly_n)) AS ring, \
                   ST_NPoints(ST_ExteriorRing(ST_GeometryN({geom_4326_expr}, gs1.poly_n))) AS n_pts \
            FROM {table} \
            CROSS JOIN generate_series(1, ST_NumGeometries({qgeom})) AS gs1(poly_n) \
            WHERE {where_sql} \
            LIMIT %s \
         ) AS rings \
         CROSS JOIN LATERAL generate_series(1, rings.n_pts - 1) AS gs2(seg_n) \
         WHERE rings.n_pts > 1"
    );
    params.push(P::Int(MAX_BOUNDARY_POLYGONS));

    let mut conn = ctx.gis(&[layer]).await?;
    Ok(conn.fetch_all(&sql, &params).await?)
}

async fn fetch_network_rows_uncached(
    ctx: &Ctx,
    layer: &Value,
    args: &JsonMap,
    include_geom: bool,
) -> Result<Vec<JsonMap>> {
    let geometry_kind = layer.get("geometry_kind").and_then(Value::as_str).unwrap_or("").to_lowercase();
    if geometry_kind == "polygon" || geometry_kind == "multipolygon" {
        return fetch_polygon_boundary_edges(ctx, layer, args, include_geom).await;
    }

    let table = ctx.qualified_table(layer);
    let geom_col = layer_geom_col(layer);
    let srid = get_layer_srid(layer);

    let segment_type_field = match args.get("segment_type_field").filter(|v| truthy(v)) {
        Some(value) => py_str(value).trim().to_string(),
        None => "segment_type".to_string(),
    };
    let fields = str_list(layer.get("fields"));
    let has_segment_type = fields.contains(&segment_type_field);

    // Name column: "name" if the layer has it, else the first *_name / name_*.
    let name_col = if fields.iter().any(|f| f == "name") {
        Some("name")
    } else {
        fields.iter().map(String::as_str).find(|f| f.ends_with("_name") || f.starts_with("name_"))
    };

    let qgeom = quote_col(geom_col);
    let (where_sql, where_params) = bbox_clause(args, geom_col, srid)?;

    let segment_type_sql = if has_segment_type {
        format!("{}::text AS segment_type", quote_col(&segment_type_field))
    } else {
        "NULL::text AS segment_type".to_string()
    };
    let name_sql = match name_col {
        Some(col) => format!("{}::text AS name", quote_col(col)),
        None => "NULL::text AS name".to_string(),
    };

    // ST_Dump explodes a MULTILINESTRING into simple LINESTRINGs, so that
    // ST_StartPoint / ST_EndPoint work. A simple LINESTRING gives one row.
    let geom_dump_4326 = geom_to_4326(&format!("(ST_Dump({qgeom})).geom"), srid);
    let geom_geojson_sql =
        if include_geom { format!(", ST_AsGeoJSON({geom_dump_4326}) AS geom_geojson") } else { String::new() };

    let sql = format!(
        "SELECT {id} AS id, {name_sql}, {segment_type_sql}, \
            ST_X(ST_StartPoint({geom_dump_4326}))::float AS start_lon, \
            ST_Y(ST_StartPoint({geom_dump_4326}))::float AS start_lat, \
            ST_X(ST_EndPoint({geom_dump_4326}))::float AS end_lon, \
            ST_Y(ST_EndPoint({geom_dump_4326}))::float AS end_lat, \
            ST_Length({geom_dump_4326}::geography)::float AS length_m \
            {geom_geojson_sql} \
         FROM {table} WHERE {where_sql}",
        id = quote_col(layer_id_col(layer)),
    );

    let mut conn = ctx.gis(&[layer]).await?;
    Ok(conn.fetch_all(&sql, &where_params).await?)
}

// ── Segment cache ──────────────────────────────────────────────────────────
// Reading the segments is the expensive part of the network tools, and one
// analysis usually chains several of them (route, cost, service area) over
// the same layer and bbox. They are kept for a few seconds by (database,
// layer, bbox); the data can lag the database by that much.
// AGENTS_GIS_NETWORK_CACHE_TTL_S=0 disables it.

pub const NETWORK_CACHE_MAX_ENTRIES: usize = 16;
pub const NETWORK_CACHE_MAX_ROWS: usize = 50_000;

/// Segment rows by request key, with the time they were stored.
#[derive(Default)]
pub struct NetworkRowsCache {
    entries: Mutex<HashMap<String, (f64, Arc<Vec<JsonMap>>)>>,
}

impl NetworkRowsCache {
    /// Rows stored under `key` no longer than `ttl_s` ago.
    pub fn get(&self, key: &str, now: f64, ttl_s: f64) -> Option<Arc<Vec<JsonMap>>> {
        let entries = self.entries.lock().expect("network cache lock");
        entries.get(key).filter(|(stored_at, _)| now - stored_at <= ttl_s).map(|(_, rows)| rows.clone())
    }

    /// Stores rows read at `stored_at`, then drops what expired as of `now`
    /// (the time the request started) and, if there are still too many
    /// entries, the oldest ones. Results that are too large are not kept.
    pub fn put(&self, key: String, rows: Arc<Vec<JsonMap>>, stored_at: f64, now: f64, ttl_s: f64) {
        if rows.len() > NETWORK_CACHE_MAX_ROWS {
            return;
        }
        let mut entries = self.entries.lock().expect("network cache lock");
        entries.insert(key, (stored_at, rows));
        entries.retain(|_, (ts, _)| now - *ts <= ttl_s);
        while entries.len() > NETWORK_CACHE_MAX_ENTRIES {
            let oldest = entries
                .iter()
                .min_by(|a, b| a.1 .0.total_cmp(&b.1 .0))
                .map(|(key, _)| key.clone())
                .expect("non-empty cache");
            entries.remove(&oldest);
        }
    }

    pub fn len(&self) -> usize {
        self.entries.lock().expect("network cache lock").len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        self.entries.lock().expect("network cache lock").clear();
    }
}

static NETWORK_ROWS_CACHE: Lazy<NetworkRowsCache> = Lazy::new(NetworkRowsCache::default);
static CLOCK_START: Lazy<Instant> = Lazy::new(Instant::now);

fn monotonic_s() -> f64 {
    CLOCK_START.elapsed().as_secs_f64()
}

/// Empties the process-wide segment cache.
pub fn clear_network_rows_cache() {
    NETWORK_ROWS_CACHE.clear();
}

/// Identity of the database a layer is read from: the connection of the
/// agent (by alias) or the global one.
fn gis_db_identity(ctx: &Ctx, layer: &Value) -> String {
    let Some(agent) = ctx.agent.as_deref().filter(|agent| !agent.connections().is_empty()) else {
        return ctx.settings().gis_db_alias.clone();
    };
    let conns = agent.connections();
    let alias_of = |conn: &Value| conn.get("alias").and_then(Value::as_str).unwrap_or("default").to_string();
    let alias = match layer.get("_db_alias").and_then(Value::as_str).filter(|a| !a.is_empty()) {
        Some(alias) => alias.to_string(),
        None => conns
            .iter()
            .find(|c| c.get("is_default").map(truthy).unwrap_or(false))
            .or_else(|| conns.first())
            .map(alias_of)
            .unwrap_or_else(|| "default".to_string()),
    };
    format!("_agent_{}__{alias}", agent.id)
}

/// Cache key of a request: what decides which rows the query returns. The
/// points of the route are not part of it, only the layer and the bbox.
pub fn network_rows_cache_key(ctx: &Ctx, layer: &Value, args: &JsonMap, include_geom: bool) -> String {
    let or_empty = |value: Option<&Value>, empty: Value| value.filter(|v| truthy(v)).cloned().unwrap_or(empty);
    to_sorted_json(&json!({
        "db": gis_db_identity(ctx, layer),
        "table": ctx.qualified_table(layer),
        "geom_col": layer.get("geom_col").cloned().unwrap_or(Value::Null),
        "id_col": layer.get("id_col").cloned().unwrap_or(Value::Null),
        "srid": get_layer_srid(layer),
        "kind": layer.get("geometry_kind").cloned().unwrap_or(Value::Null),
        "fields": or_empty(layer.get("fields"), json!([])),
        "bbox": or_empty(args.get("bbox"), json!({})),
        "segment_type_field": args.get("segment_type_field").cloned().unwrap_or(Value::Null),
        "include_geom": include_geom,
    }))
}

/// Network segments of the layer, from the cache when a recent request read
/// the same ones.
pub async fn fetch_network_rows(
    ctx: &Ctx,
    layer: &Value,
    args: &JsonMap,
    include_geom: bool,
) -> Result<Arc<Vec<JsonMap>>> {
    let ttl_s = ctx.settings().gis_network_cache_ttl_s;
    // Negated on purpose: a NaN TTL also disables the cache.
    if !(ttl_s > 0.0) {
        return Ok(Arc::new(fetch_network_rows_uncached(ctx, layer, args, include_geom).await?));
    }

    let key = network_rows_cache_key(ctx, layer, args, include_geom);
    let now = monotonic_s();
    if let Some(rows) = NETWORK_ROWS_CACHE.get(&key, now, ttl_s) {
        return Ok(rows);
    }

    let rows = Arc::new(fetch_network_rows_uncached(ctx, layer, args, include_geom).await?);
    NETWORK_ROWS_CACHE.put(key, rows.clone(), monotonic_s(), now, ttl_s);
    Ok(rows)
}

/// Rows for a tool: `Err(result)` is the failed result to answer with.
async fn rows_or_failure(
    ctx: &Ctx,
    layer: &Value,
    args: &JsonMap,
    include_geom: bool,
) -> Result<std::result::Result<Arc<Vec<JsonMap>>, ToolResult>> {
    match fetch_network_rows(ctx, layer, args, include_geom).await {
        Ok(rows) => Ok(Ok(rows)),
        Err(err) => match err.downcast_ref::<InvalidArgs>() {
            Some(invalid) => Ok(Err(ToolResult::err(invalid.0.clone()))),
            None => Err(err),
        },
    }
}

// ── Shared argument handling ───────────────────────────────────────────────

/// `(lon, lat)` of a point argument. `Err` carries the text of the failed result.
fn point_arg(args: &JsonMap, key: &str, numeric_error: &str) -> std::result::Result<(f64, f64), String> {
    let point = args.get(key).filter(|v| truthy(v));
    let coord = |name: &str| point.and_then(|p| p.get(name)).filter(|v| !v.is_null());
    let (Some(lon), Some(lat)) = (coord("lon"), coord("lat")) else {
        return Err(format!("{key}.lon and {key}.lat are required"));
    };
    match (py_float(lon), py_float(lat)) {
        (Ok(lon), Ok(lat)) => Ok((lon, lat)),
        _ => Err(numeric_error.to_string()),
    }
}

fn max_snap_distance(args: &JsonMap) -> f64 {
    arg_f64(args, "max_snap_distance_m", 250.0).clamp(1.0, 5000.0)
}

fn point_json(lon: f64, lat: f64) -> Value {
    json!({"lon": lon, "lat": lat})
}

fn node_json(graph: &NetworkGraph, node: usize) -> Value {
    let (lon, lat) = graph.node(node);
    point_json(lon, lat)
}

/// Adds the geometry of a segment to its item, when asked for and present.
fn add_geom(item: &mut JsonMap, edge: &Edge, include_geom: bool) {
    if !include_geom || !truthy(&edge.geom_geojson) {
        return;
    }
    let geom = match edge.geom_geojson.as_str().and_then(truncate_geojson_text) {
        Some(cut) => Value::String(cut),
        None => edge.geom_geojson.clone(),
    };
    item.insert("geom_geojson".to_string(), geom);
}

/// Item of a costed segment (route and service area).
fn cost_item(edge: &Edge, include_geom: bool) -> Value {
    let mut item = JsonMap::new();
    item.insert("segment_id".into(), edge.segment_id.clone());
    item.insert("segment_name".into(), edge.segment_name.clone());
    item.insert("segment_type".into(), edge.segment_type.clone());
    item.insert("length_m".into(), num(edge.length_m));
    item.insert("edge_cost".into(), num(edge.weight));
    add_geom(&mut item, edge, include_geom);
    Value::Object(item)
}

fn layer_or_failure(ctx: &Ctx, args: &JsonMap) -> std::result::Result<(String, Value), ToolResult> {
    let layer_name = arg_str(args, "layer");
    if layer_name.is_empty() {
        return Err(ToolResult::err("layer is required"));
    }
    match ctx.layer_cfg(&layer_name) {
        Some(layer) => Ok((layer_name, layer)),
        None => Err(ToolResult::err(format!("Unknown layer: {layer_name}"))),
    }
}

fn cost_schema_properties() -> Vec<(&'static str, Value)> {
    vec![
        ("metric", json!({"type": "string", "enum": ["length", "cost"]})),
        ("length_weight", json!({"type": "number"})),
        ("segment_type_field", json!({"type": "string"})),
        ("segment_type_costs", json!({"type": "object"})),
        ("segment_penalties", json!({"type": "object"})),
        ("segment_type_penalties", json!({"type": "object"})),
    ]
}

fn schema(properties: Vec<(&'static str, Value)>, required: &[&str]) -> Value {
    let properties: JsonMap = properties.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    json!({"type": "object", "properties": properties, "required": required})
}

// ── spatial.network_trace ──────────────────────────────────────────────────

pub struct SpatialNetworkTraceTool;

#[async_trait]
impl Tool for SpatialNetworkTraceTool {
    fn name(&self) -> &'static str {
        "spatial.network_trace"
    }

    fn description(&self) -> &'static str {
        "Traces a path through a linear network between two points on a line layer."
    }

    fn input_schema(&self) -> Value {
        schema(
            vec![
                ("layer", json!({"type": "string"})),
                ("start_point", point_schema()),
                ("end_point", point_schema()),
                ("bbox", bbox_schema()),
                ("include_geom", json!({"type": "boolean"})),
                ("max_snap_distance_m", json!({"type": "number"})),
            ],
            &["layer", "start_point", "end_point"],
        )
    }

    async fn invoke(&self, ctx: &Ctx, args: &JsonMap) -> Result<ToolResult> {
        let (layer_name, layer) = match layer_or_failure(ctx, args) {
            Ok(found) => found,
            Err(failure) => return Ok(failure),
        };

        let numeric_error = "start_point/end_point must contain numeric lon/lat";
        let (start_lon, start_lat) = match point_arg(args, "start_point", numeric_error) {
            Ok(point) => point,
            Err(error) => return Ok(ToolResult::err(error)),
        };
        let (end_lon, end_lat) = match point_arg(args, "end_point", numeric_error) {
            Ok(point) => point,
            Err(error) => return Ok(ToolResult::err(error)),
        };

        let include_geom = arg_bool(args, "include_geom");
        let max_snap_distance_m = max_snap_distance(args);

        let rows = match rows_or_failure(ctx, &layer, args, include_geom).await? {
            Ok(rows) => rows,
            Err(failure) => return Ok(failure),
        };

        // Answer without a path: `snaps` are the snap distances, once known.
        let not_found = |reason: &str, snaps: Option<(f64, f64)>| {
            let mut data = JsonMap::new();
            data.insert("layer".into(), json!(layer_name));
            data.insert("path_found".into(), json!(false));
            data.insert("reason".into(), json!(reason));
            data.insert("start_point".into(), point_json(start_lon, start_lat));
            data.insert("end_point".into(), point_json(end_lon, end_lat));
            if let Some((start_snap_m, end_snap_m)) = snaps {
                data.insert("start_snap_m".into(), num(start_snap_m));
                data.insert("end_snap_m".into(), num(end_snap_m));
            }
            data.insert("segment_ids".into(), json!([]));
            data.insert("segment_names".into(), json!([]));
            data.insert("total_length_m".into(), json!(0.0));
            data.insert("node_count".into(), json!(0));
            data.insert("include_geom".into(), json!(include_geom));
            ToolResult::ok(Value::Object(data))
        };

        if rows.is_empty() {
            return Ok(not_found("no_segments_in_scope", None));
        }

        let graph = build_network_graph(&rows, &RouteCostOptions::default());
        if graph.node_count() == 0 {
            return Ok(not_found("no_valid_network_nodes", None));
        }

        let (Some((start_node, start_snap_m)), Some((end_node, end_snap_m))) =
            (graph.nearest_node(start_lon, start_lat), graph.nearest_node(end_lon, end_lat))
        else {
            return Ok(not_found("unable_to_snap_nodes", None));
        };

        if start_snap_m > max_snap_distance_m || end_snap_m > max_snap_distance_m {
            return Ok(not_found("snap_distance_exceeded", Some((start_snap_m, end_snap_m))));
        }

        let Some(path_nodes) = shortest_path(&graph, start_node, end_node) else {
            return Ok(not_found("no_path", Some((start_snap_m, end_snap_m))));
        };

        let mut segment_ids = Vec::new();
        let mut segment_names = Vec::new();
        let mut total_length_m = 0.0;
        let mut path_items = Vec::new();

        for pair in path_nodes.windows(2) {
            let edge = graph.edge_between(pair[0], pair[1]).expect("consecutive path nodes share an edge");
            segment_ids.push(edge.segment_id.clone());
            segment_names.push(edge.segment_name.clone());
            total_length_m += edge.length_m;

            let mut item = JsonMap::new();
            item.insert("segment_id".into(), edge.segment_id.clone());
            item.insert("segment_name".into(), edge.segment_name.clone());
            item.insert("length_m".into(), num(edge.length_m));
            add_geom(&mut item, edge, include_geom);
            path_items.push(Value::Object(item));
        }

        Ok(ToolResult::ok(json!({
            "layer": layer_name,
            "path_found": true,
            "start_point": point_json(start_lon, start_lat),
            "end_point": point_json(end_lon, end_lat),
            "start_snap_node": node_json(&graph, start_node),
            "end_snap_node": node_json(&graph, end_node),
            "start_snap_m": start_snap_m,
            "end_snap_m": end_snap_m,
            "segment_ids": segment_ids,
            "segment_names": segment_names,
            "total_length_m": total_length_m,
            "node_count": path_nodes.len(),
            "path_items": path_items,
            "include_geom": include_geom,
            "max_snap_distance_m": max_snap_distance_m,
        })))
    }
}

// ── spatial.route_cost ─────────────────────────────────────────────────────

pub struct SpatialRouteCostTool;

#[async_trait]
impl Tool for SpatialRouteCostTool {
    fn name(&self) -> &'static str {
        "spatial.route_cost"
    }

    fn description(&self) -> &'static str {
        "Computes the optimal network route with a configurable cost by length, type, penalties and restrictions."
    }

    fn input_schema(&self) -> Value {
        let mut properties = vec![
            ("layer", json!({"type": "string"})),
            ("start_point", point_schema()),
            ("end_point", point_schema()),
        ];
        properties.extend(cost_schema_properties());
        properties.extend([
            (
                "restrictions",
                json!({
                    "type": "object",
                    "properties": {
                        "forbidden_segment_ids": {"type": "array"},
                        "forbidden_segment_types": {"type": "array"},
                        "max_segment_length_m": {"type": "number"},
                    },
                }),
            ),
            ("bbox", json!({"type": "object"})),
            ("include_geom", json!({"type": "boolean"})),
            ("max_snap_distance_m", json!({"type": "number"})),
        ]);
        schema(properties, &["layer", "start_point", "end_point"])
    }

    async fn invoke(&self, ctx: &Ctx, args: &JsonMap) -> Result<ToolResult> {
        let (layer_name, layer) = match layer_or_failure(ctx, args) {
            Ok(found) => found,
            Err(failure) => return Ok(failure),
        };

        let numeric_error = "start_point/end_point must contain numeric lon/lat";
        let (start_lon, start_lat) = match point_arg(args, "start_point", numeric_error) {
            Ok(point) => point,
            Err(error) => return Ok(ToolResult::err(error)),
        };
        let (end_lon, end_lat) = match point_arg(args, "end_point", numeric_error) {
            Ok(point) => point,
            Err(error) => return Ok(ToolResult::err(error)),
        };

        let include_geom = arg_bool(args, "include_geom");
        let max_snap_distance_m = max_snap_distance(args);
        let options = parse_route_cost_options(args)?;

        let rows = match rows_or_failure(ctx, &layer, args, include_geom).await? {
            Ok(rows) => rows,
            Err(failure) => return Ok(failure),
        };

        let not_found =
            |reason: &str| ToolResult::ok(json!({"layer": layer_name, "path_found": false, "reason": reason}));

        let graph = build_network_graph(&rows, &options);
        if graph.node_count() == 0 {
            return Ok(not_found("empty_graph"));
        }

        let (Some((start_node, start_snap_m)), Some((end_node, end_snap_m))) =
            (graph.nearest_node(start_lon, start_lat), graph.nearest_node(end_lon, end_lat))
        else {
            return Ok(not_found("unable_to_snap_nodes"));
        };
        if start_snap_m > max_snap_distance_m || end_snap_m > max_snap_distance_m {
            return Ok(not_found("snap_distance_exceeded"));
        }

        let Some(path_nodes) = shortest_path(&graph, start_node, end_node) else {
            return Ok(not_found("no_path"));
        };

        let mut path_items = Vec::new();
        let mut segment_ids = Vec::new();
        let mut segment_types = Vec::new();
        let mut total_length_m = 0.0;
        let mut total_cost = 0.0;

        for pair in path_nodes.windows(2) {
            let edge = graph.edge_between(pair[0], pair[1]).expect("consecutive path nodes share an edge");
            segment_ids.push(edge.segment_id.clone());
            segment_types.push(edge.segment_type.clone());
            total_length_m += edge.length_m;
            total_cost += edge.weight;
            path_items.push(cost_item(edge, include_geom));
        }

        Ok(ToolResult::ok(json!({
            "layer": layer_name,
            "metric": options.metric,
            "path_found": true,
            "start_point": point_json(start_lon, start_lat),
            "end_point": point_json(end_lon, end_lat),
            "start_snap_node": node_json(&graph, start_node),
            "end_snap_node": node_json(&graph, end_node),
            "start_snap_m": start_snap_m,
            "end_snap_m": end_snap_m,
            "segment_ids": segment_ids,
            "segment_types": segment_types,
            "total_length_m": total_length_m,
            "total_cost": total_cost,
            "node_count": path_nodes.len(),
            "path_items": path_items,
            "cost_config": {
                "length_weight": options.length_weight,
                "segment_type_costs": mapping_json(&options.segment_type_costs),
                "segment_penalties": mapping_json(&options.segment_penalties),
                "segment_type_penalties": mapping_json(&options.segment_type_penalties),
            },
            "restrictions_applied": {
                "forbidden_segment_ids": options.forbidden_segment_ids,
                "forbidden_segment_types": options.forbidden_segment_types,
                "max_segment_length_m": options.max_segment_length_m,
            },
        })))
    }
}

// ── spatial.network_service_area ───────────────────────────────────────────

/// Nodes listed in the answer of a service area, at most.
const MAX_REACHABLE_NODES_LISTED: usize = 500;

/// Cost limit applied when the request gives no limit at all.
const DEFAULT_MAX_COST: f64 = 1500.0;

fn ratio(part: f64, total: f64) -> f64 {
    if total > 0.0 { part / total } else { 0.0 }
}

/// `max(0.0, float(args[key]))`, or None when the limit is not given.
fn limit_arg(args: &JsonMap, key: &str) -> Result<Option<f64>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => Ok(Some(py_float(value)?.max(0.0))),
    }
}

pub struct SpatialNetworkServiceAreaTool;

#[async_trait]
impl Tool for SpatialNetworkServiceAreaTool {
    fn name(&self) -> &'static str {
        "spatial.network_service_area"
    }

    fn description(&self) -> &'static str {
        "Computes the service area/reach over the network topology from an origin, limited by cost or distance."
    }

    fn input_schema(&self) -> Value {
        let mut properties = vec![
            ("layer", json!({"type": "string"})),
            ("origin_point", point_schema()),
            ("max_cost", json!({"type": "number"})),
            ("max_distance_m", json!({"type": "number"})),
        ];
        properties.extend(cost_schema_properties());
        properties.extend([
            ("restrictions", json!({"type": "object"})),
            ("bbox", json!({"type": "object"})),
            ("include_geom", json!({"type": "boolean"})),
            ("max_snap_distance_m", json!({"type": "number"})),
        ]);
        schema(properties, &["layer", "origin_point"])
    }

    async fn invoke(&self, ctx: &Ctx, args: &JsonMap) -> Result<ToolResult> {
        let (layer_name, layer) = match layer_or_failure(ctx, args) {
            Ok(found) => found,
            Err(failure) => return Ok(failure),
        };

        let (origin_lon, origin_lat) =
            match point_arg(args, "origin_point", "origin_point must contain numeric lon/lat") {
                Ok(point) => point,
                Err(error) => return Ok(ToolResult::err(error)),
            };

        let include_geom = arg_bool(args, "include_geom");
        let max_snap_distance_m = max_snap_distance(args);
        let options = parse_route_cost_options(args)?;

        let mut max_cost = limit_arg(args, "max_cost")?;
        let max_distance_m = limit_arg(args, "max_distance_m")?;
        if max_cost.is_none() && max_distance_m.is_none() {
            max_cost = Some(DEFAULT_MAX_COST);
        }

        let rows = match rows_or_failure(ctx, &layer, args, include_geom).await? {
            Ok(rows) => rows,
            Err(failure) => return Ok(failure),
        };

        let unreachable =
            |reason: &str| ToolResult::ok(json!({"layer": layer_name, "reachable": false, "reason": reason}));

        let graph = build_network_graph(&rows, &options);
        if graph.node_count() == 0 {
            return Ok(unreachable("empty_graph"));
        }

        let Some((origin_node, origin_snap_m)) = graph.nearest_node(origin_lon, origin_lat) else {
            return Ok(unreachable("unable_to_snap_origin"));
        };
        if origin_snap_m > max_snap_distance_m {
            return Ok(unreachable("snap_distance_exceeded"));
        }

        let area = compute_service_area(&graph, origin_node, max_cost, max_distance_m);

        let mut segment_ids = Vec::new();
        let mut segment_types = Vec::new();
        let mut total_reachable_length_m = 0.0;
        let mut total_reachable_cost = 0.0;
        let mut segments = Vec::new();

        let edges = graph.edges();
        let total_network_length_m = py_sum(edges.iter().map(|edge| edge.length_m));
        let total_network_cost = py_sum(edges.iter().map(|edge| edge.weight));
        for edge in &edges {
            // A segment is served when both of its ends are reachable.
            if !area.contains(edge.a) || !area.contains(edge.b) {
                continue;
            }
            segment_ids.push(edge.segment_id.clone());
            segment_types.push(edge.segment_type.clone());
            total_reachable_length_m += edge.length_m;
            total_reachable_cost += edge.weight;
            segments.push(cost_item(edge, include_geom));
        }

        let reachable_nodes = &area.reachable_nodes;
        let coverage_bbox = if reachable_nodes.is_empty() {
            Value::Null
        } else {
            let coords: Vec<(f64, f64)> = reachable_nodes.iter().map(|n| graph.node(*n)).collect();
            let lons = || coords.iter().map(|c| c.0);
            let lats = || coords.iter().map(|c| c.1);
            json!({
                "west": lons().fold(f64::INFINITY, f64::min),
                "south": lats().fold(f64::INFINITY, f64::min),
                "east": lons().fold(f64::NEG_INFINITY, f64::max),
                "north": lats().fold(f64::NEG_INFINITY, f64::max),
            })
        };

        let listed_nodes: Vec<Value> = reachable_nodes
            .iter()
            .take(MAX_REACHABLE_NODES_LISTED)
            .map(|node| {
                let (lon, lat) = graph.node(*node);
                json!({
                    "lon": lon,
                    "lat": lat,
                    "cost_from_origin": area.cost_distances.get(*node).unwrap_or(0.0),
                })
            })
            .collect();

        Ok(ToolResult::ok(json!({
            "layer": layer_name,
            "reachable": !reachable_nodes.is_empty(),
            "origin_point": point_json(origin_lon, origin_lat),
            "origin_snap_node": node_json(&graph, origin_node),
            "origin_snap_m": origin_snap_m,
            "metric": options.metric,
            "limits": {
                "max_cost": max_cost,
                "max_distance_m": max_distance_m,
            },
            "reachable_node_count": reachable_nodes.len(),
            "reachable_segment_count": segment_ids.len(),
            "reachable_segment_ids": segment_ids,
            "reachable_segment_types": segment_types,
            "total_reachable_length_m": total_reachable_length_m,
            "total_reachable_cost": total_reachable_cost,
            "coverage_summary": {
                "total_network_nodes": graph.node_count(),
                "total_network_segments": edges.len(),
                "total_network_length_m": total_network_length_m,
                "total_network_cost": total_network_cost,
                "node_coverage_ratio": ratio(reachable_nodes.len() as f64, graph.node_count() as f64),
                "segment_coverage_ratio": ratio(segments.len() as f64, edges.len() as f64),
                "length_coverage_ratio": ratio(total_reachable_length_m, total_network_length_m),
                "cost_coverage_ratio": ratio(total_reachable_cost, total_network_cost),
            },
            "reachable_nodes": listed_nodes,
            "coverage_bbox": coverage_bbox,
            "service_segments": segments,
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(n: usize) -> Arc<Vec<JsonMap>> {
        Arc::new(vec![JsonMap::new(); n])
    }

    #[test]
    fn cache_entries_expire() {
        let cache = NetworkRowsCache::default();
        cache.put("k".into(), rows(1), 1000.0, 1000.0, 30.0);
        assert!(cache.get("k", 1030.0, 30.0).is_some());
        assert!(cache.get("k", 1031.0, 30.0).is_none());
        assert!(cache.get("other", 1000.0, 30.0).is_none());
    }

    #[test]
    fn cache_is_bounded_and_drops_the_oldest() {
        let cache = NetworkRowsCache::default();
        for i in 0..NETWORK_CACHE_MAX_ENTRIES + 10 {
            cache.put(format!("k{i}"), rows(1), i as f64 * 0.001, 0.0, 30.0);
        }
        assert_eq!(cache.len(), NETWORK_CACHE_MAX_ENTRIES);
        assert!(cache.get("k0", 1.0, 30.0).is_none());
        assert!(cache.get(&format!("k{}", NETWORK_CACHE_MAX_ENTRIES + 9), 1.0, 30.0).is_some());
    }

    #[test]
    fn storing_drops_expired_entries_and_skips_huge_results() {
        let cache = NetworkRowsCache::default();
        cache.put("old".into(), rows(1), 0.0, 0.0, 30.0);
        cache.put("new".into(), rows(1), 100.0, 100.0, 30.0);
        assert_eq!(cache.len(), 1);
        cache.put("huge".into(), rows(NETWORK_CACHE_MAX_ROWS + 1), 100.0, 100.0, 30.0);
        assert_eq!(cache.len(), 1);
        cache.clear();
        assert!(cache.is_empty());
    }

    #[test]
    fn point_arguments_are_validated() {
        let args = json!({"a": {"lon": "-6.5", "lat": 37}, "b": {"lon": 1}, "c": {"lon": "x", "lat": 1}});
        let args = args.as_object().unwrap();
        assert_eq!(point_arg(args, "a", "numeric"), Ok((-6.5, 37.0)));
        assert_eq!(point_arg(args, "b", "numeric"), Err("b.lon and b.lat are required".to_string()));
        assert_eq!(point_arg(args, "c", "numeric"), Err("numeric".to_string()));
        assert_eq!(point_arg(args, "missing", "numeric"), Err("missing.lon and missing.lat are required".into()));
    }
}
