//! The viewer: `GET /` serves the built `index.html`, and its assets live
//! under `/static/` (the base path of the Vite build), as WhiteNoise served
//! them from `frontend/dist`.

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::header::{HeaderValue, ACCESS_CONTROL_ALLOW_ORIGIN, CACHE_CONTROL};
use axum::http::{Method, StatusCode};
use axum::response::Response;
use tower::ServiceExt;
use tower_http::services::ServeDir;

use crate::resp::{self, with_header};
use crate::AppState;

/// `GET /`
pub async fn index(State(state): State<AppState>, method: Method) -> Response {
    if !matches!(method, Method::GET | Method::HEAD) {
        return with_header(resp::empty(StatusCode::METHOD_NOT_ALLOWED), "allow", "GET, HEAD, OPTIONS");
    }
    let path = state.settings().frontend_dist.join("index.html");
    match tokio::fs::read_to_string(&path).await {
        Ok(page) => resp::html(StatusCode::OK, page),
        Err(err) => {
            // Django raises TemplateDoesNotExist here.
            tracing::error!("the viewer is not built ({}): {err}", path.display());
            resp::server_error()
        }
    }
}

/// `/static/<path>`: a file of the built viewer.
pub async fn asset(State(state): State<AppState>, request: Request) -> Response {
    let (mut parts, _body) = request.into_parts();
    let files = ServeDir::new(&state.settings().frontend_dist).append_index_html_on_directories(false);
    if !matches!(parts.method, Method::GET | Method::HEAD) {
        return with_header(resp::empty(StatusCode::METHOD_NOT_ALLOWED), "allow", "GET, HEAD");
    }
    // The file service sees the path without the /static prefix.
    let inner = parts.uri.path().strip_prefix("/static").unwrap_or("/").to_string();
    match inner.parse() {
        Ok(uri) => parts.uri = uri,
        Err(_) => return resp::not_found_page(),
    }
    let served = files.oneshot(Request::from_parts(parts, Body::empty())).await;
    let mut response = match served {
        Ok(response) => response.map(Body::new),
        Err(never) => match never {},
    };
    if response.status() == StatusCode::NOT_FOUND {
        return resp::not_found_page();
    }
    if response.status().is_success() || response.status() == StatusCode::NOT_MODIFIED {
        // WhiteNoise defaults: any origin may load the assets, and they are
        // cached for a minute (not at all while developing).
        let max_age = if state.settings().debug { "max-age=0, public" } else { "max-age=60, public" };
        response.headers_mut().insert(CACHE_CONTROL, HeaderValue::from_static(max_age));
        response.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    }
    response
}
