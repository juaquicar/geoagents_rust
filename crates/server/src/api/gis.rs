//! `/api/gis/`: layer catalog, features by bbox, vector tiles and the
//! connection test. Port of agents_gis/views.py.

use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::header::{HeaderValue, CACHE_CONTROL, CONTENT_TYPE};
use axum::http::{Method, StatusCode};
use axum::response::Response;
use geoagents_common::access::can_manage_agent;
use geoagents_common::gis::{bbox_in_layer_srid, geom_to_4326, get_layer_srid, layer_geom_col, layer_id_col, quote_col};
use geoagents_common::introspection::export_gis_layers_catalog;
use geoagents_common::models::User;
use geoagents_common::util::{str_list, truncate_chars, truthy};
use geoagents_common::{params, Ctx};
use geoagents_gis::{inspect, mvt};
use serde_json::{json, Map, Value};

use super::agents::{connection_alias, same_target};
use super::runs::json_id;
use super::{fetch_visible_agent, options_response};
use crate::auth::require_user;
use crate::resp::{self, py_str, Fail, HttpResult, Req};
use crate::AppState;

const GET_ALLOW: &str = "GET, HEAD, OPTIONS";

fn agent_not_found() -> Fail {
    Fail(resp::error(StatusCode::NOT_FOUND, "Agent not found"))
}

fn layer_not_found(layer_name: &str) -> Response {
    resp::error(StatusCode::NOT_FOUND, &format!("Capa '{layer_name}' no encontrada"))
}

/// Authenticated user of a read-only endpoint, or the answer to another method.
async fn get_only(state: &AppState, req: &Req, name: &str) -> Result<Result<User, Response>, Fail> {
    let user = require_user(state, &req.headers).await?;
    Ok(match req.method {
        Method::GET | Method::HEAD => Ok(user),
        Method::OPTIONS => Err(options_response(name, GET_ALLOW)),
        _ => Err(resp::method_not_allowed(&req.method, GET_ALLOW)),
    })
}

/// GIS context of a request: the agent's own connections and catalog, or the
/// global catalog for agent 0. Only agents the user can use: the endpoints
/// read from their databases.
async fn agent_context(state: &AppState, user: &User, agent_id: i64) -> Result<Ctx, Fail> {
    let ctx = state.ctx();
    if agent_id == 0 {
        return Ok(ctx);
    }
    let agent = fetch_visible_agent(state.db(), user, agent_id).await?.ok_or_else(agent_not_found)?;
    Ok(ctx.with_agent(Arc::new(agent)))
}

/// `GET /api/gis/layers/`: the global layer catalog.
pub async fn layers(State(state): State<AppState>, req: Req) -> HttpResult {
    if let Err(response) = get_only(&state, &req, "Gis Layer List").await? {
        return Ok(response);
    }
    if state.settings().gis_db_alias.is_empty() {
        return Ok(resp::ok(&json!([])));
    }
    let texts = |value: Option<&Value>| -> Vec<Value> {
        value
            .and_then(Value::as_array)
            .map(|items| items.iter().map(|item| Value::String(py_str(item))).collect())
            .unwrap_or_default()
    };
    let text = |value: Option<&Value>| Value::String(value.map(py_str).unwrap_or_default());
    let items: Vec<Value> = export_gis_layers_catalog(&state.ctx(), false)
        .iter()
        .map(|layer| {
            json!({
                "name": text(layer.get("name")),
                "table": text(layer.get("table")),
                "geom_col": text(layer.get("geom_col")),
                "id_col": text(layer.get("id_col")),
                "fields": texts(layer.get("fields")),
                "filter_fields": texts(layer.get("filter_fields")),
            })
        })
        .collect();
    Ok(resp::ok(&Value::Array(items)))
}

/// `GET /api/gis/features/?layer=&west=&south=&east=&north=[&agent_id=]`:
/// GeoJSON features of a layer inside a bbox, up to GIS_MAP_LAYER_MAX_FEATURES.
pub async fn features(State(state): State<AppState>, req: Req) -> HttpResult {
    let user = match get_only(&state, &req, "Gis Layer Features").await? {
        Ok(user) => user,
        Err(response) => return Ok(response),
    };
    let ctx = match req.query_param("agent_id").filter(|raw| !raw.is_empty()) {
        Some(raw) => {
            let agent_id: i64 = raw.trim().parse().map_err(|_| agent_not_found())?;
            let agent = fetch_visible_agent(state.db(), &user, agent_id).await?.ok_or_else(agent_not_found)?;
            state.ctx().with_agent(Arc::new(agent))
        }
        None => state.ctx(),
    };

    let layer_name = req.query_param("layer").unwrap_or("").trim().to_string();
    if layer_name.is_empty() {
        return Ok(resp::error(StatusCode::BAD_REQUEST, "Parameter 'layer' is required"));
    }
    let Some(layer_cfg) = ctx.layer_cfg(&layer_name) else {
        return Ok(layer_not_found(&layer_name));
    };
    let coordinate = |name: &str| req.query_param(name).and_then(|raw| raw.trim().parse::<f64>().ok());
    let (Some(west), Some(south), Some(east), Some(north)) =
        (coordinate("west"), coordinate("south"), coordinate("east"), coordinate("north"))
    else {
        return Ok(resp::error(
            StatusCode::BAD_REQUEST,
            "bbox parameters required: west, south, east, north",
        ));
    };

    let max_features = state.settings().gis_map_layer_max_features;
    let table = ctx.qualified_table(&layer_cfg);
    let qgeom = quote_col(layer_geom_col(&layer_cfg));
    let srid = get_layer_srid(&layer_cfg);
    let geom4326 = geom_to_4326(&qgeom, srid);
    let envelope = bbox_in_layer_srid(srid);
    let mut select_cols = vec![quote_col(layer_id_col(&layer_cfg))];
    select_cols.extend(str_list(layer_cfg.get("fields")).iter().map(|field| quote_col(field)));
    let select_fields = select_cols.join(", ");

    let mut conn = ctx.gis(&[&layer_cfg]).await.map_err(anyhow::Error::from)?;
    let total = conn
        .fetch_value(
            &format!(
                "SELECT COUNT(*)::int FROM {table} WHERE {qgeom} IS NOT NULL AND ST_Intersects({qgeom}, {envelope})"
            ),
            &params![west, south, east, north],
        )
        .await
        .map_err(anyhow::Error::from)?;
    let rows = conn
        .fetch_all(
            &format!(
                "SELECT {select_fields}, ST_AsGeoJSON({geom4326}) AS geom_geojson FROM {table} \
                 WHERE {qgeom} IS NOT NULL AND ST_Intersects({qgeom}, {envelope}) LIMIT %s"
            ),
            &params![west, south, east, north, max_features],
        )
        .await
        .map_err(anyhow::Error::from)?;
    drop(conn);

    let features: Vec<Value> = rows
        .into_iter()
        .filter_map(|mut row| {
            let geometry = match row.remove("geom_geojson")? {
                Value::String(text) => serde_json::from_str::<Value>(&text).ok()?,
                Value::Null => return None,
                // A driver that already decoded the JSON.
                other => other,
            };
            Some(json!({"type": "Feature", "geometry": geometry, "properties": row}))
        })
        .collect();
    Ok(resp::ok(&json!({
        "layer": layer_name,
        "total": total,
        "count": features.len(),
        "max_features": max_features,
        "features": features,
    })))
}

/// `GET /api/gis/mvt/bridge/?agent_id=<id>`: render contract. Per layer, the
/// tile URL template and the MapLibre style layers, ready to add to the map.
pub async fn mvt_bridge(State(state): State<AppState>, req: Req) -> HttpResult {
    let user = match get_only(&state, &req, "Gis Mvt Bridge").await? {
        Ok(user) => user,
        Err(response) => return Ok(response),
    };
    let agent_id: i64 = match req.query_param("agent_id").filter(|raw| !raw.is_empty()) {
        Some(raw) => raw.trim().parse().map_err(|_| agent_not_found())?,
        None => 0,
    };
    let ctx = agent_context(&state, &user, agent_id).await?;
    Ok(resp::ok(&mvt::build_bridge(state.settings(), &ctx.gis_layers(), agent_id)))
}

fn tile_response(tile: Vec<u8>) -> Response {
    let mut response = if tile.is_empty() {
        resp::empty(StatusCode::NO_CONTENT)
    } else {
        let mut response = Response::new(Body::from(tile));
        response
            .headers_mut()
            .insert(CONTENT_TYPE, HeaderValue::from_static("application/vnd.mapbox-vector-tile"));
        response
    };
    // Short and private cache: tiles depend on the user and on live data.
    response.headers_mut().insert(CACHE_CONTROL, HeaderValue::from_static("private, max-age=60"));
    response
}

/// Digits only, as Django's `<int:...>` path converter.
fn path_int(raw: &str) -> Option<i64> {
    (!raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit())).then(|| raw.parse().ok()).flatten()
}

/// `GET /api/gis/tiles/<agent_id>/<layer>/<z>/<x>/<y>.mvt`: a vector tile of
/// a layer. agent_id 0 uses the global catalog.
pub async fn tile(
    State(state): State<AppState>,
    Path((agent_id, layer_name, z, x, y)): Path<(String, String, String, String, String)>,
    req: Req,
) -> HttpResult {
    // A URL whose numbers are not numbers matches no route.
    let numbers = (
        path_int(&agent_id),
        path_int(&z),
        path_int(&x),
        y.strip_suffix(".mvt").and_then(path_int),
    );
    let (Some(agent_id), Some(z), Some(x), Some(y)) = numbers else {
        return Ok(resp::not_found_page());
    };
    let user = match get_only(&state, &req, "Gis Layer Tile").await? {
        Ok(user) => user,
        Err(response) => return Ok(response),
    };
    let ctx = agent_context(&state, &user, agent_id).await?;

    if !mvt::tile_is_valid(z, x, y) {
        return Ok(resp::error(StatusCode::BAD_REQUEST, "Tile out of range"));
    }
    let Some(layer_cfg) = ctx.layer_cfg(&layer_name) else {
        return Ok(layer_not_found(&layer_name));
    };
    // Below the minimum zoom a tile covers half the table: it is not served.
    if z < mvt::mvt_min_zoom(state.settings()) {
        return Ok(tile_response(Vec::new()));
    }

    let (sql, sql_params) = mvt::build_tile_sql(&ctx, &layer_cfg, z, x, y);
    let tile = async {
        let mut conn = ctx.gis(&[&layer_cfg]).await?;
        conn.fetch_bytes(&sql, &sql_params).await
    }
    .await;
    match tile {
        Ok(bytes) => Ok(tile_response(bytes.unwrap_or_default())),
        Err(err) => {
            tracing::error!("Error generating tile {layer_name}/{z}/{x}/{y}: {err}");
            Ok(resp::error(StatusCode::INTERNAL_SERVER_ERROR, "The tile could not be generated"))
        }
    }
}

/// `POST /api/gis/connections/test/` with `{"connection": {host, port,
/// db_name, user, password, sslmode}, "agent_id": 3}`.
///
/// Tests the connection and returns its schemas and tables with geometry, to
/// choose in the viewer what goes into the catalog of the agent. With
/// `agent_id` and an empty password, the one stored in that agent is used if
/// the connection still points to the same server and user.
pub async fn connection_test(State(state): State<AppState>, req: Req) -> HttpResult {
    const ALLOW: &str = "POST, OPTIONS";
    let user = require_user(&state, &req.headers).await?;
    match req.method {
        Method::POST => {}
        Method::OPTIONS => return Ok(options_response("Gis Connection Test", ALLOW)),
        _ => return Ok(resp::method_not_allowed(&req.method, ALLOW)),
    }
    let data = req.data()?;
    let Some(raw) = data.get("connection").and_then(Value::as_object) else {
        return Ok(resp::error(StatusCode::BAD_REQUEST, "connection must be an object"));
    };
    let mut conn: Map<String, Value> = raw
        .iter()
        .filter(|(key, _)| !key.starts_with('_'))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let missing: Vec<&str> = ["host", "db_name", "user"]
        .into_iter()
        .filter(|key| resp::py_str_or_empty(conn.get(*key)).trim().is_empty())
        .collect();
    if !missing.is_empty() {
        return Ok(resp::ok(&json!({"ok": false, "error": format!("Missing: {}", missing.join(", "))})));
    }

    let agent_ref = data.get("agent_id").filter(|value| truthy(value));
    if let (Some(agent_ref), false) = (agent_ref, conn.get("password").map(truthy).unwrap_or(false)) {
        let agent = match json_id(Some(agent_ref)) {
            Some(agent_id) => fetch_visible_agent(state.db(), &user, agent_id).await?,
            None => None,
        };
        let Some(agent) = agent.filter(|agent| can_manage_agent(&user, agent)) else {
            return Err(agent_not_found());
        };
        let alias = connection_alias(&conn);
        for stored in agent.connections().iter().filter_map(Value::as_object) {
            if connection_alias(stored) == alias && same_target(stored, &conn) {
                let password = stored.get("password").filter(|value| truthy(value)).cloned();
                conn.insert("password".into(), password.unwrap_or_else(|| json!("")));
            }
        }
    }

    match inspect::probe_connection(state.settings(), &Value::Object(conn)).await {
        Ok(result) => {
            let mut body = Map::new();
            body.insert("ok".into(), Value::Bool(true));
            if let Value::Object(result) = result {
                body.extend(result);
            }
            Ok(resp::ok(&Value::Object(body)))
        }
        Err(err) => {
            let message = format!("{err:#}");
            let message = if message.trim().is_empty() { "Error".to_string() } else { message.trim().to_string() };
            Ok(resp::ok(&json!({"ok": false, "error": truncate_chars(&message, 600)})))
        }
    }
}
