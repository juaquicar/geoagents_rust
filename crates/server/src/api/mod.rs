//! The REST API under `/api/`.

pub mod agents;
pub mod gis;
pub mod llm;
pub mod runs;
pub mod token;
pub mod tools;

use axum::extract::State;
use axum::http::{Method, StatusCode};
use geoagents_common::access::visible_agents_sql;
use geoagents_common::models::{Agent, User};
use serde_json::{json, Value};
use sqlx::PgPool;

use crate::auth::require_user;
use crate::http::request_origin;
use crate::resp::{self, Fail, HttpResult, Req};
use crate::AppState;

/// Field errors of a serializer: `{"field": ["message"]}`, in field order.
pub(crate) type FieldErrors = serde_json::Map<String, Value>;

pub(crate) fn add_error(errors: &mut FieldErrors, field: &str, message: impl Into<String>) {
    let message = Value::String(message.into());
    match errors.get_mut(field).and_then(Value::as_array_mut) {
        Some(list) => list.push(message),
        None => {
            errors.insert(field.to_string(), Value::Array(vec![message]));
        }
    }
}

pub(crate) const NULL: &str = "Este campo no puede ser nulo.";
pub(crate) const REQUIRED: &str = "Este campo es requerido.";

/// A serializer needs an object: anything else is a `non_field_errors`.
pub(crate) fn require_object(data: &Value) -> Result<&serde_json::Map<String, Value>, Fail> {
    data.as_object().ok_or_else(|| {
        let mut errors = FieldErrors::new();
        add_error(
            &mut errors,
            "non_field_errors",
            format!(
                "Datos inválidos. Se esperaba un diccionario pero es un {}.",
                resp::py_type_name(data)
            ),
        );
        Fail(resp::validation_error(errors))
    })
}

/// DRF's CharField: text, or a number written as text; trimmed.
pub(crate) fn char_field(value: &Value, allow_blank: bool, max_length: Option<usize>) -> Result<String, String> {
    let text = match value {
        Value::Null => return Err(NULL.to_string()),
        Value::String(text) => text.trim().to_string(),
        Value::Number(number) => number.to_string(),
        _ => return Err("No es una cadena válida.".to_string()),
    };
    if text.is_empty() && !allow_blank {
        return Err("Este campo no puede estar en blanco.".to_string());
    }
    if let Some(max_length) = max_length {
        if text.chars().count() > max_length {
            return Err(format!("Asegúrese de que este campo no tenga más de {max_length} caracteres."));
        }
    }
    Ok(text)
}

/// DRF's BooleanField.
pub(crate) fn bool_field(value: &Value) -> Result<bool, String> {
    const INVALID: &str = "Debe ser un booleano válido.";
    match value {
        Value::Null => Err(NULL.to_string()),
        Value::Bool(flag) => Ok(*flag),
        Value::Number(number) => match number.as_f64() {
            Some(n) if n == 1.0 => Ok(true),
            Some(n) if n == 0.0 => Ok(false),
            _ => Err(INVALID.to_string()),
        },
        Value::String(text) => match text.to_lowercase().as_str() {
            "true" | "t" | "y" | "yes" | "on" | "1" => Ok(true),
            "false" | "f" | "n" | "no" | "off" | "0" => Ok(false),
            _ => Err(INVALID.to_string()),
        },
        _ => Err(INVALID.to_string()),
    }
}

/// The agent with that id, if the user can use it.
pub(crate) async fn fetch_visible_agent(pool: &PgPool, user: &User, id: i64) -> sqlx::Result<Option<Agent>> {
    let condition = visible_agents_sql(user, "a", 2);
    let sql = format!("SELECT a.* FROM agents a WHERE a.id = $1 AND {condition}");
    let mut query = sqlx::query_as(&sql).bind(id);
    if condition != "TRUE" {
        query = query.bind(user.id);
    }
    query.fetch_optional(pool).await
}

/// Agents the user can use. `extra` is more SQL after the visibility
/// condition (`AND ... ORDER BY ...`), without parameters.
pub(crate) async fn fetch_visible_agents(pool: &PgPool, user: &User, extra: &str) -> sqlx::Result<Vec<Agent>> {
    let condition = visible_agents_sql(user, "a", 1);
    let sql = format!("SELECT a.* FROM agents a WHERE {condition} {extra}");
    let mut query = sqlx::query_as(&sql);
    if condition != "TRUE" {
        query = query.bind(user.id);
    }
    query.fetch_all(pool).await
}

/// Primary key of a detail URL. A value that is not a number matches nothing.
pub(crate) fn parse_pk(raw: &str) -> Result<i64, Fail> {
    raw.trim().parse().map_err(|_| Fail(resp::object_not_found(None)))
}

/// Answer to OPTIONS: a short description of the endpoint.
pub(crate) fn options_response(name: &str, allow: &str) -> axum::response::Response {
    resp::with_header(
        resp::ok(&json!({
            "name": name,
            "description": "",
            "renders": ["application/json"],
            "parses": ["application/json", "application/x-www-form-urlencoded"],
        })),
        "allow",
        allow,
    )
}

/// `GET /api/`: the entry point DRF's router adds.
pub async fn root(State(state): State<AppState>, req: Req) -> HttpResult {
    const ALLOW: &str = "GET, HEAD, OPTIONS";
    require_user(&state, &req.headers).await?;
    match req.method {
        Method::GET | Method::HEAD => {
            let origin = request_origin(state.settings(), &req.headers);
            Ok(resp::ok(&json!({
                "agents": format!("{origin}/api/agents/"),
                "runs": format!("{origin}/api/runs/"),
            })))
        }
        Method::OPTIONS => Ok(options_response("Api Root", ALLOW)),
        _ => Ok(resp::method_not_allowed(&req.method, ALLOW)),
    }
}

pub(crate) fn no_content() -> axum::response::Response {
    resp::empty(StatusCode::NO_CONTENT)
}
