//! `GET /api/tools/`: the registered tools. Port of agents_tools/views.py.

use axum::extract::State;
use axum::http::Method;
use serde_json::Value;

use super::options_response;
use crate::auth::require_user;
use crate::resp::{self, HttpResult, Req};
use crate::AppState;

pub async fn list(State(state): State<AppState>, req: Req) -> HttpResult {
    const ALLOW: &str = "GET, HEAD, OPTIONS";
    require_user(&state, &req.headers).await?;
    match req.method {
        Method::GET | Method::HEAD => Ok(resp::ok(&Value::Array(state.app.registry.export_catalog(&[])))),
        Method::OPTIONS => Ok(options_response("Tool List", ALLOW)),
        _ => Ok(resp::method_not_allowed(&req.method, ALLOW)),
    }
}
