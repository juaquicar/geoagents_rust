//! Responses in the shapes Django and Django REST Framework produce, and the
//! request wrapper the handlers work with.
//!
//! DRF authenticates and checks permissions before it looks at the method or
//! the body, so every route takes any method and the handler decides: that
//! keeps the order of the 401 / 403 / 404 / 405 answers.

use std::net::SocketAddr;

use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, FromRequest, Request};
use axum::http::header::{self, HeaderName, HeaderValue};
use axum::http::{HeaderMap, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use chrono::{DateTime, SecondsFormat, Utc};
use serde_json::{json, Map, Value};

/// Largest request body accepted (Django's DATA_UPLOAD_MAX_MEMORY_SIZE).
const MAX_BODY_BYTES: usize = 2_621_440;

/// An early answer: handlers return `Result<Response, Fail>` and use `?`.
pub struct Fail(pub Response);

impl IntoResponse for Fail {
    fn into_response(self) -> Response {
        self.0
    }
}

impl From<Response> for Fail {
    fn from(response: Response) -> Self {
        Fail(response)
    }
}

impl From<sqlx::Error> for Fail {
    fn from(err: sqlx::Error) -> Self {
        tracing::error!("database error: {err}");
        Fail(server_error())
    }
}

impl From<anyhow::Error> for Fail {
    fn from(err: anyhow::Error) -> Self {
        tracing::error!("internal error: {err:#}");
        Fail(server_error())
    }
}

pub type HttpResult = Result<Response, Fail>;

pub fn json(status: StatusCode, value: &Value) -> Response {
    let mut response = Response::new(Body::from(value.to_string()));
    *response.status_mut() = status;
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    response
}

pub fn ok(value: &Value) -> Response {
    json(StatusCode::OK, value)
}

/// `{"detail": "..."}`, the body of DRF's API exceptions.
pub fn detail(status: StatusCode, message: &str) -> Response {
    json(status, &json!({"detail": message}))
}

/// `{"error": "..."}`, the body the views of GeoAgents write themselves.
pub fn error(status: StatusCode, message: &str) -> Response {
    json(status, &json!({"error": message}))
}

pub fn empty(status: StatusCode) -> Response {
    let mut response = Response::new(Body::empty());
    *response.status_mut() = status;
    response
}

pub fn html(status: StatusCode, body: String) -> Response {
    let mut response = Response::new(Body::from(body));
    *response.status_mut() = status;
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8"));
    response
}

fn error_page(title: &str, details: &str) -> String {
    format!(
        "\n<!doctype html>\n<html lang=\"en\">\n<head>\n  <title>{title}</title>\n</head>\n<body>\n  \
         <h1>{title}</h1><p>{details}</p>\n</body>\n</html>\n"
    )
}

/// Django's page for a URL that matches no route.
pub fn not_found_page() -> Response {
    html(
        StatusCode::NOT_FOUND,
        error_page("Not Found", "The requested resource was not found on this server."),
    )
}

pub fn bad_request_page() -> Response {
    html(StatusCode::BAD_REQUEST, error_page("Bad Request (400)", ""))
}

pub fn server_error() -> Response {
    html(StatusCode::INTERNAL_SERVER_ERROR, error_page("Server Error (500)", ""))
}

pub fn forbidden_page(details: &str) -> Response {
    html(StatusCode::FORBIDDEN, error_page("403 Forbidden", details))
}

pub fn with_header(mut response: Response, name: &'static str, value: &str) -> Response {
    if let Ok(value) = HeaderValue::from_str(value) {
        response.headers_mut().insert(HeaderName::from_static(name), value);
    }
    response
}

// ── DRF exceptions ─────────────────────────────────────────────────────────

pub fn not_authenticated() -> Response {
    with_header(
        detail(StatusCode::UNAUTHORIZED, "Las credenciales de autenticación no se proveyeron."),
        "www-authenticate",
        "Token",
    )
}

pub fn authentication_failed(message: &str) -> Response {
    with_header(detail(StatusCode::UNAUTHORIZED, message), "www-authenticate", "Token")
}

pub fn permission_denied(message: Option<&str>) -> Response {
    detail(
        StatusCode::FORBIDDEN,
        message.unwrap_or("Usted no tiene permiso para realizar esta acción."),
    )
}

/// 404 of a detail route. `model` is the Django model name ("Agent", "Run");
/// None is the answer to a primary key that is not a number.
pub fn object_not_found(model: Option<&str>) -> Response {
    match model {
        Some(model) => detail(StatusCode::NOT_FOUND, &format!("No {model} matches the given query.")),
        None => detail(StatusCode::NOT_FOUND, "No encontrado."),
    }
}

pub fn method_not_allowed(method: &Method, allow: &str) -> Response {
    with_header(
        detail(StatusCode::METHOD_NOT_ALLOWED, &format!("Método \"{method}\" no permitido.")),
        "allow",
        allow,
    )
}

/// 400 with `{"field": ["message", ...]}`.
pub fn validation_error(errors: Map<String, Value>) -> Response {
    json(StatusCode::BAD_REQUEST, &Value::Object(errors))
}

// ── Request ────────────────────────────────────────────────────────────────

/// The parts of a request the handlers need, with the body already read.
pub struct Req {
    pub method: Method,
    pub path: String,
    pub query: Vec<(String, String)>,
    pub headers: HeaderMap,
    pub body: Bytes,
    pub peer: Option<SocketAddr>,
}

impl<S: Send + Sync> FromRequest<S> for Req {
    type Rejection = Response;

    async fn from_request(request: Request, _state: &S) -> Result<Self, Self::Rejection> {
        let (parts, body) = request.into_parts();
        let body = axum::body::to_bytes(body, MAX_BODY_BYTES)
            .await
            .map_err(|_| bad_request_page())?;
        let query = form_urlencoded::parse(parts.uri.query().unwrap_or("").as_bytes())
            .into_owned()
            .collect();
        Ok(Req {
            method: parts.method,
            path: parts.uri.path().to_string(),
            query,
            peer: parts.extensions.get::<ConnectInfo<SocketAddr>>().map(|info| info.0),
            headers: parts.headers,
            body,
        })
    }
}

impl Req {
    /// First value of a query parameter (`request.query_params.get`).
    pub fn query_param(&self, name: &str) -> Option<&str> {
        // Django's QueryDict.get returns the last value of a repeated key.
        self.query.iter().rev().find(|(key, _)| key == name).map(|(_, value)| value.as_str())
    }

    pub fn header(&self, name: &str) -> &str {
        self.headers.get(name).and_then(|value| value.to_str().ok()).unwrap_or("")
    }

    fn media_type(&self) -> String {
        self.header("content-type").split(';').next().unwrap_or("").trim().to_ascii_lowercase()
    }

    /// Body as form fields (`request.POST`): empty unless it is url-encoded.
    pub fn form(&self) -> Vec<(String, String)> {
        if self.media_type() == "application/x-www-form-urlencoded" {
            form_urlencoded::parse(&self.body).into_owned().collect()
        } else {
            Vec::new()
        }
    }

    /// `request.data` of DRF: the parsed JSON (or form) body; `{}` when there
    /// is no body.
    pub fn data(&self) -> Result<Value, Fail> {
        if self.body.is_empty() {
            return Ok(Value::Object(Map::new()));
        }
        let media_type = self.media_type();
        match media_type.as_str() {
            "application/json" => serde_json::from_slice(&self.body).map_err(|err| {
                Fail(detail(StatusCode::BAD_REQUEST, &format!("JSON parse error - {err}")))
            }),
            "application/x-www-form-urlencoded" => {
                let mut data = Map::new();
                for (key, value) in form_urlencoded::parse(&self.body).into_owned() {
                    data.insert(key, Value::String(value));
                }
                Ok(Value::Object(data))
            }
            _ => Err(Fail(detail(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                &format!("Tipo de medio \"{media_type}\" incompatible en la solicitud."),
            ))),
        }
    }
}

/// Value of a form field, as `QueryDict.get` (the last one wins).
pub fn form_get<'a>(form: &'a [(String, String)], name: &str) -> Option<&'a str> {
    form.iter().rev().find(|(key, _)| key == name).map(|(_, value)| value.as_str())
}

// ── Values ─────────────────────────────────────────────────────────────────

/// A timestamp as the API writes it: RFC 3339, UTC, microseconds.
pub fn ts(value: &DateTime<Utc>) -> Value {
    Value::String(value.to_rfc3339_opts(SecondsFormat::Micros, true))
}

pub fn opt_ts(value: &Option<DateTime<Utc>>) -> Value {
    value.as_ref().map(ts).unwrap_or(Value::Null)
}

/// `dict.get(key, default)`: the default only when the key is missing.
pub fn get_or(map: &Value, key: &str, default: Value) -> Value {
    map.get(key).cloned().unwrap_or(default)
}

/// `dict.get(key) or default`: the default also for falsy values.
pub fn get_truthy(map: &Value, key: &str, default: Value) -> Value {
    match map.get(key) {
        Some(value) if geoagents_common::util::truthy(value) => value.clone(),
        _ => default,
    }
}

/// `str(value or "")` with Python's text for numbers and booleans.
pub fn py_str_or_empty(value: Option<&Value>) -> String {
    match value {
        Some(value) if geoagents_common::util::truthy(value) => py_str(value),
        _ => String::new(),
    }
}

/// `str(value)` for JSON scalars.
pub fn py_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Null => "None".to_string(),
        other => other.to_string(),
    }
}

/// Python's name for the type of a JSON value (`type(x).__name__`).
pub fn py_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}
