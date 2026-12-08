//! `/api/agents/`: the agents a user can use, and their management.
//! Port of the agent parts of agents_core/serializers.py and views.py.

use axum::extract::{Path, State};
use axum::http::{Method, StatusCode};
use geoagents_common::access::can_manage_agent;
use geoagents_common::models::{Agent, User};
use geoagents_common::secrets::encrypt_connections;
use geoagents_common::util::truthy;
use serde_json::{json, Map, Value};

use super::{
    add_error, bool_field, char_field, fetch_visible_agent, fetch_visible_agents, no_content, options_response,
    parse_pk, require_object, FieldErrors, NULL, REQUIRED,
};
use crate::auth::require_user;
use crate::resp::{self, opt_ts, py_str_or_empty, ts, Fail, HttpResult, Req};
use crate::AppState;

const PROFILES: [&str; 3] = ["compact", "rich", "investigate"];
/// What someone who only uses the agent may see of a GIS connection.
const PUBLIC_CONNECTION_KEYS: [&str; 4] = ["alias", "schema", "schemas", "is_default"];
const TARGET_KEYS: [&str; 4] = ["host", "port", "db_name", "user"];
const NOT_MANAGER: &str = "Solo el propietario del agente o un administrador puede modificarlo.";

/// The agent as the API returns it. Passwords never leave: a manager sees
/// the connection with `has_password`, anyone else only its public keys.
pub fn agent_json(agent: &Agent, user: &User) -> Value {
    let can_manage = can_manage_agent(user, agent);
    let connections: Vec<Value> = agent
        .connections()
        .iter()
        .filter_map(Value::as_object)
        .map(|conn| {
            let mut item = Map::new();
            if can_manage {
                for (key, value) in conn.iter().filter(|(key, _)| key.as_str() != "password") {
                    item.insert(key.clone(), value.clone());
                }
                let has_password = conn.get("password").map(truthy).unwrap_or(false);
                item.insert("has_password".into(), Value::Bool(has_password));
            } else {
                for key in PUBLIC_CONNECTION_KEYS {
                    if let Some(value) = conn.get(key) {
                        item.insert(key.to_string(), value.clone());
                    }
                }
            }
            Value::Object(item)
        })
        .collect();
    json!({
        "id": agent.id,
        "name": agent.name,
        "owner": agent.owner_id,
        "can_manage": can_manage,
        "system_prompt": agent.system_prompt,
        "is_active": agent.is_active,
        "tool_allowlist": agent.tool_allowlist,
        "profile": agent.profile,
        "llm_model": agent.llm_model,
        "created_at": ts(&agent.created_at),
        "gis_db_connections": connections,
        "gis_layers_catalog": agent.gis_layers_catalog,
        "gis_catalog_updated_at": opt_ts(&agent.gis_catalog_updated_at),
        "gis_layers_count": agent.layers().len(),
    })
}

/// The alias of a connection (`conn.get("alias") or "default"`).
pub(crate) fn connection_alias(conn: &Map<String, Value>) -> String {
    match conn.get("alias") {
        Some(Value::String(alias)) if !alias.is_empty() => alias.clone(),
        Some(other) if truthy(other) => resp::py_str(other),
        _ => "default".to_string(),
    }
}

/// True if both connections point to the same server, database and user.
pub(crate) fn same_target(stored: &Map<String, Value>, conn: &Map<String, Value>) -> bool {
    TARGET_KEYS
        .iter()
        .all(|key| py_str_or_empty(stored.get(*key)) == py_str_or_empty(conn.get(*key)))
}

/// Cleans the connections sent by the client. `stored` are the ones the
/// agent already has (None when creating).
pub(crate) fn validate_connections(value: &Value, stored: Option<&Value>) -> Result<Value, String> {
    let Some(list) = value.as_array() else {
        return Err("Debe ser una lista de conexiones.".to_string());
    };
    let stored: Vec<&Map<String, Value>> = stored
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(Value::as_object).collect())
        .unwrap_or_default();
    // With a repeated alias the last stored connection wins, as in a dict.
    let previous_for = |alias: &str| stored.iter().rev().find(|conn| connection_alias(conn) == alias).copied();

    let mut cleaned = Vec::with_capacity(list.len());
    let mut seen: Vec<String> = Vec::new();
    for item in list {
        let Some(raw) = item.as_object() else {
            return Err("Cada conexión debe ser un objeto.".to_string());
        };
        // Out goes what is only state of the viewer form ("_...").
        let mut conn: Map<String, Value> = raw
            .iter()
            .filter(|(key, _)| key.as_str() != "has_password" && !key.starts_with('_'))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        for key in ["schemas", "tables"] {
            let Some(items) = conn.get(key) else { continue };
            let names: Option<Vec<&str>> = items.as_array().and_then(|items| items.iter().map(Value::as_str).collect());
            let Some(names) = names else {
                return Err(format!("'{key}' debe ser una lista de nombres."));
            };
            let mut unique: Vec<Value> = Vec::new();
            for name in names.iter().map(|name| name.trim()).filter(|name| !name.is_empty()) {
                if !unique.iter().any(|seen| seen.as_str() == Some(name)) {
                    unique.push(Value::String(name.to_string()));
                }
            }
            conn.insert(key.to_string(), Value::Array(unique));
        }
        if let Some(schemas) = conn.get("schemas").and_then(Value::as_array).filter(|s| !s.is_empty()).cloned() {
            // `schema` is the default schema of the connection.
            let current = conn.get("schema").cloned().unwrap_or(Value::Null);
            if !schemas.contains(&current) {
                conn.insert("schema".into(), schemas[0].clone());
            }
        }
        let alias = connection_alias(&conn);
        if seen.contains(&alias) {
            return Err(format!("Alias de conexión duplicado: {alias}"));
        }
        seen.push(alias.clone());

        // The API never returns the password, so the client sends it empty
        // when editing: the stored one is kept, but only if the connection
        // still points to the same server and user. A stored credential
        // cannot be redirected to another host.
        if !conn.get("password").map(truthy).unwrap_or(false) {
            let kept = previous_for(&alias)
                .filter(|previous| same_target(previous, &conn))
                .and_then(|previous| previous.get("password"))
                .filter(|password| truthy(password))
                .cloned();
            conn.insert("password".into(), kept.unwrap_or_else(|| Value::String(String::new())));
        }
        cleaned.push(Value::Object(conn));
    }
    Ok(Value::Array(cleaned))
}

/// Validated fields of a create or update; None = not sent.
#[derive(Default)]
struct AgentInput {
    name: Option<String>,
    system_prompt: Option<String>,
    is_active: Option<bool>,
    tool_allowlist: Option<Value>,
    profile: Option<String>,
    llm_model: Option<String>,
    gis_db_connections: Option<Value>,
}

async fn validate(
    state: &AppState,
    data: &Value,
    partial: bool,
    instance: Option<&Agent>,
) -> Result<AgentInput, Fail> {
    let data = require_object(data)?;
    let mut errors = FieldErrors::new();
    let mut input = AgentInput::default();

    match data.get("name") {
        None if !partial => add_error(&mut errors, "name", REQUIRED),
        None => {}
        Some(value) => match char_field(value, false, None) {
            Err(message) => add_error(&mut errors, "name", message),
            Ok(name) => {
                let taken: bool =
                    sqlx::query_scalar("SELECT EXISTS (SELECT 1 FROM agents WHERE name = $1 AND id <> $2)")
                        .bind(&name)
                        .bind(instance.map(|agent| agent.id).unwrap_or(0))
                        .fetch_one(state.db())
                        .await?;
                if taken {
                    add_error(&mut errors, "name", "Este campo debe ser único.");
                }
                if name.chars().count() > 120 {
                    add_error(&mut errors, "name", "Asegúrese de que este campo no tenga más de 120 caracteres.");
                }
                input.name = Some(name);
            }
        },
    }
    if let Some(value) = data.get("system_prompt") {
        match char_field(value, true, None) {
            Ok(text) => input.system_prompt = Some(text),
            Err(message) => add_error(&mut errors, "system_prompt", message),
        }
    }
    if let Some(value) = data.get("is_active") {
        match bool_field(value) {
            Ok(flag) => input.is_active = Some(flag),
            Err(message) => add_error(&mut errors, "is_active", message),
        }
    }
    if let Some(value) = data.get("tool_allowlist") {
        if value.is_null() {
            add_error(&mut errors, "tool_allowlist", NULL);
        } else {
            input.tool_allowlist = Some(value.clone());
        }
    }
    if let Some(value) = data.get("profile") {
        match value {
            Value::Null => add_error(&mut errors, "profile", NULL),
            Value::String(profile) if PROFILES.contains(&profile.as_str()) => input.profile = Some(profile.clone()),
            other => add_error(
                &mut errors,
                "profile",
                format!("\"{}\" no es una elección válida.", resp::py_str(other)),
            ),
        }
    }
    if let Some(value) = data.get("llm_model") {
        match char_field(value, true, Some(200)) {
            Ok(text) => input.llm_model = Some(text),
            Err(message) => add_error(&mut errors, "llm_model", message),
        }
    }
    if let Some(value) = data.get("gis_db_connections") {
        if value.is_null() {
            add_error(&mut errors, "gis_db_connections", NULL);
        } else {
            match validate_connections(value, instance.map(|agent| &agent.gis_db_connections)) {
                Ok(cleaned) => input.gis_db_connections = Some(cleaned),
                Err(message) => add_error(&mut errors, "gis_db_connections", message),
            }
        }
    }

    if errors.is_empty() {
        Ok(input)
    } else {
        Err(Fail(resp::validation_error(errors)))
    }
}

/// A unique violation that slipped past the check (two requests at once) is
/// the same validation error, not a server error.
fn name_taken(err: sqlx::Error) -> Fail {
    match &err {
        sqlx::Error::Database(db) if db.code().as_deref() == Some("23505") => {
            let mut errors = FieldErrors::new();
            add_error(&mut errors, "name", "Este campo debe ser único.");
            Fail(resp::validation_error(errors))
        }
        _ => err.into(),
    }
}

/// Runs the GIS introspection of the agent and stores the catalog. Does not
/// fail: the error comes back as text.
pub(crate) async fn run_inspect(state: &AppState, agent: &mut Agent) -> Option<String> {
    let catalog = match state.engine.inspect_agent_gis(state.settings(), agent).await {
        Ok(catalog) => catalog,
        Err(err) => return Some(format!("{err:#}")),
    };
    let updated = sqlx::query_as::<_, Agent>(
        "UPDATE agents SET gis_layers_catalog = $1, gis_catalog_updated_at = now() WHERE id = $2 RETURNING *",
    )
    .bind(Value::Array(catalog))
    .bind(agent.id)
    .fetch_one(state.db())
    .await;
    match updated {
        Ok(row) => {
            *agent = row;
            None
        }
        Err(err) => Some(err.to_string()),
    }
}

fn has_connections(agent: &Agent) -> bool {
    truthy(&agent.gis_db_connections)
}

async fn list(state: &AppState, user: &User) -> HttpResult {
    let agents = fetch_visible_agents(state.db(), user, "ORDER BY a.id DESC").await?;
    let items: Vec<Value> = agents.iter().map(|agent| agent_json(agent, user)).collect();
    Ok(resp::ok(&Value::Array(items)))
}

async fn create(state: &AppState, user: &User, req: &Req) -> HttpResult {
    let input = validate(state, &req.data()?, false, None).await?;
    let connections = input.gis_db_connections.unwrap_or_else(|| json!([]));
    let mut agent: Agent = sqlx::query_as(
        "INSERT INTO agents (name, owner_id, system_prompt, is_active, tool_allowlist, profile, llm_model, \
         gis_db_connections) VALUES ($1, $2, $3, $4, $5, $6, $7, $8) RETURNING *",
    )
    .bind(input.name.unwrap_or_default())
    .bind(user.id)
    .bind(input.system_prompt.unwrap_or_default())
    .bind(input.is_active.unwrap_or(true))
    .bind(input.tool_allowlist.unwrap_or_else(|| json!([])))
    .bind(input.profile.unwrap_or_else(|| "compact".to_string()))
    .bind(input.llm_model.unwrap_or_default())
    .bind(encrypt_connections(state.settings(), &connections))
    .fetch_one(state.db())
    .await
    .map_err(name_taken)?;
    if has_connections(&agent) {
        run_inspect(state, &mut agent).await;
    }
    Ok(resp::json(StatusCode::CREATED, &agent_json(&agent, user)))
}

async fn update(state: &AppState, user: &User, req: &Req, agent: Agent, partial: bool) -> HttpResult {
    let data = req.data()?;
    let input = validate(state, &data, partial, Some(&agent)).await?;
    let connections = input.gis_db_connections.unwrap_or_else(|| agent.gis_db_connections.clone());
    let mut updated: Agent = sqlx::query_as(
        "UPDATE agents SET name = $1, system_prompt = $2, is_active = $3, tool_allowlist = $4, profile = $5, \
         llm_model = $6, gis_db_connections = $7 WHERE id = $8 RETURNING *",
    )
    .bind(input.name.unwrap_or(agent.name))
    .bind(input.system_prompt.unwrap_or(agent.system_prompt))
    .bind(input.is_active.unwrap_or(agent.is_active))
    .bind(input.tool_allowlist.unwrap_or(agent.tool_allowlist))
    .bind(input.profile.unwrap_or(agent.profile))
    .bind(input.llm_model.unwrap_or(agent.llm_model))
    .bind(encrypt_connections(state.settings(), &connections))
    .bind(agent.id)
    .fetch_one(state.db())
    .await
    .map_err(name_taken)?;
    // Inspect again only if the payload carries the connections.
    if data.get("gis_db_connections").is_some() && has_connections(&updated) {
        run_inspect(state, &mut updated).await;
    }
    Ok(resp::ok(&agent_json(&updated, user)))
}

async fn delete(state: &AppState, agent: &Agent) -> HttpResult {
    match sqlx::query("DELETE FROM agents WHERE id = $1").bind(agent.id).execute(state.db()).await {
        Ok(_) => Ok(no_content()),
        // An agent with runs is protected: Django raises ProtectedError,
        // which nobody handles, so the answer is a plain 500.
        Err(sqlx::Error::Database(db)) if db.code().as_deref() == Some("23503") => {
            tracing::error!("agent {} has runs and cannot be deleted", agent.id);
            Ok(resp::server_error())
        }
        Err(err) => Err(err.into()),
    }
}

/// `/api/agents/`
pub async fn collection(State(state): State<AppState>, req: Req) -> HttpResult {
    const ALLOW: &str = "GET, POST, HEAD, OPTIONS";
    let user = require_user(&state, &req.headers).await?;
    match req.method {
        Method::GET | Method::HEAD => list(&state, &user).await,
        Method::POST => create(&state, &user, &req).await,
        Method::OPTIONS => Ok(options_response("Agent List", ALLOW)),
        _ => Ok(resp::method_not_allowed(&req.method, ALLOW)),
    }
}

/// Read: who can use the agent. Write: its owner or staff.
async fn get_object(state: &AppState, user: &User, pk: &str, method: &Method) -> Result<Agent, Fail> {
    let agent = fetch_visible_agent(state.db(), user, parse_pk(pk)?)
        .await?
        .ok_or_else(|| Fail(resp::object_not_found(Some("Agent"))))?;
    let safe = matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS);
    if !safe && !can_manage_agent(user, &agent) {
        return Err(Fail(resp::permission_denied(Some(NOT_MANAGER))));
    }
    Ok(agent)
}

/// `/api/agents/{id}/`
pub async fn item(State(state): State<AppState>, Path(pk): Path<String>, req: Req) -> HttpResult {
    const ALLOW: &str = "GET, PUT, PATCH, DELETE, HEAD, OPTIONS";
    let user = require_user(&state, &req.headers).await?;
    match req.method {
        Method::GET | Method::HEAD | Method::PUT | Method::PATCH | Method::DELETE => {}
        Method::OPTIONS => return Ok(options_response("Agent Instance", ALLOW)),
        _ => return Ok(resp::method_not_allowed(&req.method, ALLOW)),
    }
    let agent = get_object(&state, &user, &pk, &req.method).await?;
    match req.method {
        Method::PUT => update(&state, &user, &req, agent, false).await,
        Method::PATCH => update(&state, &user, &req, agent, true).await,
        Method::DELETE => delete(&state, &agent).await,
        _ => Ok(resp::ok(&agent_json(&agent, &user))),
    }
}

/// `POST /api/agents/{id}/inspect/`: runs the GIS introspection by hand.
pub async fn inspect(State(state): State<AppState>, Path(pk): Path<String>, req: Req) -> HttpResult {
    const ALLOW: &str = "POST, OPTIONS";
    let user = require_user(&state, &req.headers).await?;
    match req.method {
        Method::POST => {}
        Method::OPTIONS => return Ok(options_response("Inspect", ALLOW)),
        _ => return Ok(resp::method_not_allowed(&req.method, ALLOW)),
    }
    let mut agent = get_object(&state, &user, &pk, &req.method).await?;
    if !has_connections(&agent) {
        return Ok(resp::error(StatusCode::BAD_REQUEST, "The agent has no GIS connections configured."));
    }
    let error = run_inspect(&state, &mut agent).await;
    let mut data = agent_json(&agent, &user);
    if let Some(error) = error.filter(|error| !error.is_empty()) {
        data["inspect_error"] = Value::String(error);
    }
    Ok(resp::ok(&data))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored() -> Value {
        json!([{"alias": "main", "host": "db1.example.com", "port": 5432, "db_name": "gis", "user": "reader",
                "password": "enc:v1:abc", "schema": "public", "is_default": true}])
    }

    #[test]
    fn empty_password_keeps_the_stored_one_for_the_same_target() {
        let sent = json!([{"alias": "main", "host": "db1.example.com", "port": "5432", "db_name": "gis",
                           "user": "reader", "schema": "catastro", "has_password": true, "_probe": {"ok": true}}]);
        let cleaned = validate_connections(&sent, Some(&stored())).unwrap();
        assert_eq!(cleaned[0]["password"], "enc:v1:abc");
        assert_eq!(cleaned[0]["schema"], "catastro");
        assert!(cleaned[0].get("has_password").is_none());
        assert!(cleaned[0].get("_probe").is_none());
    }

    #[test]
    fn another_target_drops_the_stored_password() {
        for change in [json!({"host": "attacker.example.com"}), json!({"user": "other"}), json!({"port": 5433})] {
            let mut conn = json!({"alias": "main", "host": "db1.example.com", "port": 5432, "db_name": "gis",
                                  "user": "reader", "password": ""});
            conn.as_object_mut().unwrap().extend(change.as_object().unwrap().clone());
            let cleaned = validate_connections(&json!([conn]), Some(&stored())).unwrap();
            assert_eq!(cleaned[0]["password"], "");
        }
        // No stored connection with that alias, or no agent yet.
        let other = json!([{"alias": "aux", "host": "db1.example.com", "port": 5432, "db_name": "gis", "user": "reader"}]);
        assert_eq!(validate_connections(&other, Some(&stored())).unwrap()[0]["password"], "");
        assert_eq!(validate_connections(&other, None).unwrap()[0]["password"], "");
    }

    #[test]
    fn schemas_and_tables_are_cleaned() {
        let sent = json!([{"alias": "a", "schemas": [" red ", "red", "", "catastro"], "tables": ["red.nodes"],
                           "schema": "public", "password": "pw"}]);
        let cleaned = validate_connections(&sent, None).unwrap();
        assert_eq!(cleaned[0]["schemas"], json!(["red", "catastro"]));
        assert_eq!(cleaned[0]["schema"], "red");
        assert_eq!(cleaned[0]["password"], "pw");
        // A schema already among the chosen ones stays.
        let sent = json!([{"schemas": ["a", "b"], "schema": "b"}]);
        assert_eq!(validate_connections(&sent, None).unwrap()[0]["schema"], "b");
    }

    #[test]
    fn invalid_connections_are_rejected_with_the_python_messages() {
        let check = |value: Value| validate_connections(&value, None).unwrap_err();
        assert_eq!(check(json!({"a": 1})), "Debe ser una lista de conexiones.");
        assert_eq!(check(json!([1])), "Cada conexión debe ser un objeto.");
        assert_eq!(check(json!([{"schemas": "x"}])), "'schemas' debe ser una lista de nombres.");
        assert_eq!(check(json!([{"tables": [1]}])), "'tables' debe ser una lista de nombres.");
        assert_eq!(check(json!([{"alias": "a"}, {"alias": "a"}])), "Alias de conexión duplicado: a");
        assert_eq!(check(json!([{}, {"alias": "default"}])), "Alias de conexión duplicado: default");
    }
}
