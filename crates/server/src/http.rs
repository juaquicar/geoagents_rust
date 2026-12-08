//! What Django's middleware and settings did around every request: allowed
//! hosts, the proxy header, absolute URLs, security headers and the scope of
//! a public tunnel.

use axum::extract::{Request, State};
use axum::http::header::{HeaderName, HeaderValue};
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::middleware::Next;
use axum::response::Response;
use geoagents_common::Settings;
use once_cell::sync::Lazy;
use regex::Regex;

use crate::resp::{bad_request_page, html, not_found_page};
use crate::AppState;

pub const TUNNEL_HOST_SUFFIX: &str = ".trycloudflare.com";
/// What a tunnel host may reach: the MCP server and its OAuth metadata.
const TUNNEL_PUBLIC_PREFIXES: [&str; 2] = ["/mcp", "/.well-known/oauth-"];
/// The viewer assets are served before the host check, as WhiteNoise did.
pub const STATIC_PREFIX: &str = "/static/";

static HOST_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"^([a-z0-9.-]+|\[[a-f0-9]*:[a-f0-9.:]+\])(?::([0-9]+))?$").expect("valid regex")
});

/// The Host of the request as the client sent it ("" if there is none).
pub fn raw_host(headers: &HeaderMap, uri: &Uri) -> String {
    headers
        .get("host")
        .and_then(|value| value.to_str().ok())
        .map(str::to_string)
        // HTTP/2 carries it in the :authority pseudo-header.
        .or_else(|| uri.authority().map(|authority| authority.to_string()))
        .unwrap_or_default()
}

/// Domain of a Host value, lowercased and without port ("" if it is not a
/// valid host). Django's `split_domain_port`.
pub fn host_domain(host: &str) -> String {
    let host = host.to_lowercase();
    let Some(captures) = HOST_RE.captures(&host) else { return String::new() };
    let domain = captures.get(1).map(|m| m.as_str()).unwrap_or("");
    domain.strip_suffix('.').unwrap_or(domain).to_string()
}

/// Django's `validate_host`: `*` matches anything, `.example.com` the domain
/// and its subdomains, anything else exactly. An empty list matches nothing.
pub fn host_allowed(domain: &str, allowed_hosts: &[String]) -> bool {
    !domain.is_empty()
        && allowed_hosts.iter().any(|pattern| {
            let pattern = pattern.to_lowercase();
            if pattern.is_empty() {
                return false;
            }
            pattern == "*"
                || pattern == domain
                || (pattern.starts_with('.') && (domain.ends_with(&pattern) || domain == &pattern[1..]))
        })
}

/// True if the request reached the proxy over https. The header is trusted
/// only behind a proxy that sets it (`settings.behind_proxy`).
pub fn is_secure(settings: &Settings, headers: &HeaderMap) -> bool {
    settings.behind_proxy
        && headers
            .get("x-forwarded-proto")
            .and_then(|value| value.to_str().ok())
            .map(|value| value.split(',').next().unwrap_or("").trim() == "https")
            .unwrap_or(false)
}

/// `request.build_absolute_uri("/")` without the final slash.
pub fn request_origin(settings: &Settings, headers: &HeaderMap) -> String {
    let scheme = if is_secure(settings, headers) { "https" } else { "http" };
    let host = headers.get("host").and_then(|value| value.to_str().ok()).unwrap_or("localhost");
    format!("{scheme}://{host}")
}

/// Public URL of the server, without final slash. `AGENTS_PUBLIC_BASE_URL`
/// wins; otherwise the one of the request (behind a proxy or a tunnel that is
/// the public one, thanks to Host and X-Forwarded-Proto).
pub fn public_origin(settings: &Settings, headers: &HeaderMap) -> String {
    let configured = settings.public_base_url.trim().trim_end_matches('/');
    if configured.is_empty() {
        request_origin(settings, headers)
    } else {
        configured.to_string()
    }
}

/// Address of the client, for rate limits: the peer or, behind a proxy, the
/// first hop of X-Forwarded-For. Without a proxy the header is whatever the
/// client wrote, so it is ignored.
pub fn client_ip(settings: &Settings, headers: &HeaderMap, peer: Option<std::net::SocketAddr>) -> String {
    if settings.behind_proxy {
        if let Some(forwarded) = headers.get("x-forwarded-for").and_then(|value| value.to_str().ok()) {
            if !forwarded.is_empty() {
                return forwarded.split(',').next().unwrap_or("").trim().to_string();
            }
        }
    }
    peer.map(|addr| addr.ip().to_string()).unwrap_or_else(|| "unknown".to_string())
}

fn set_default(response: &mut Response, name: &'static str, value: &'static str) {
    let name = HeaderName::from_static(name);
    if !response.headers().contains_key(&name) {
        response.headers_mut().insert(name, HeaderValue::from_static(value));
    }
}

/// Headers Django's SecurityMiddleware and XFrameOptionsMiddleware add.
fn security_headers(response: &mut Response) {
    set_default(response, "x-content-type-options", "nosniff");
    set_default(response, "referrer-policy", "same-origin");
    set_default(response, "cross-origin-opener-policy", "same-origin");
    set_default(response, "x-frame-options", "DENY");
}

/// Runs around every request, in the order of the Django middleware: tunnel
/// scope, static files, host check, the view, and the security headers on
/// the way out.
pub async fn guard(State(state): State<AppState>, mut request: Request, next: Next) -> Response {
    let settings = state.settings();
    let host = raw_host(request.headers(), request.uri());
    let path = request.uri().path().to_string();

    let mut response = if tunnel_blocks(settings, &host, &path) {
        html(StatusCode::NOT_FOUND, "Only the MCP server is available through this tunnel.".to_string())
    } else if !path.starts_with(STATIC_PREFIX) && !host_allowed(&host_domain(&host), &settings.allowed_hosts) {
        tracing::warn!("Invalid HTTP_HOST header: {host:?}");
        bad_request_page()
    } else {
        if !request.headers().contains_key("host") && !host.is_empty() {
            // Handlers build absolute URLs from the Host header.
            if let Ok(value) = HeaderValue::from_str(&host) {
                request.headers_mut().insert("host", value);
            }
        }
        let response = next.run(request).await;
        if response.status() == StatusCode::NOT_FOUND && response.extensions().get::<RouteMiss>().is_some() {
            append_slash_redirect(&state, &path, response)
        } else {
            response
        }
    };
    security_headers(&mut response);
    response
}

/// With the tunnel open the whole application would be exposed under its
/// URL. Only the MCP server is needed there, so nothing else is served.
fn tunnel_blocks(settings: &Settings, host: &str, path: &str) -> bool {
    if settings.mcp_tunnel_expose_all {
        return false;
    }
    let domain = host.split(':').next().unwrap_or("").to_lowercase();
    domain.ends_with(TUNNEL_HOST_SUFFIX) && !TUNNEL_PUBLIC_PREFIXES.iter().any(|prefix| path.starts_with(prefix))
}

/// Marks the 404 of a URL that matches no route (not the 404 of a view).
#[derive(Clone, Copy)]
pub struct RouteMiss;

pub async fn fallback(uri: Uri) -> Response {
    let mut response = not_found_page();
    response.extensions_mut().insert(RouteMiss);
    // The redirect needs the query string; the guard only keeps the path.
    response.extensions_mut().insert(uri);
    response
}

/// Django's APPEND_SLASH: a URL without final slash that only exists with it
/// is answered with a permanent redirect.
fn append_slash_redirect(state: &AppState, path: &str, response: Response) -> Response {
    if path.ends_with('/') || !state.has_route(&format!("{path}/")) {
        return response;
    }
    let query = response.extensions().get::<Uri>().and_then(|uri| uri.query().map(str::to_string));
    let location = match query {
        Some(query) => format!("{path}/?{query}"),
        None => format!("{path}/"),
    };
    let mut redirect = crate::resp::empty(StatusCode::MOVED_PERMANENTLY);
    if let Ok(value) = HeaderValue::from_str(&location) {
        redirect.headers_mut().insert("location", value);
    }
    redirect
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hosts(list: &[&str]) -> Vec<String> {
        list.iter().map(|host| host.to_string()).collect()
    }

    #[test]
    fn host_patterns_follow_django() {
        let allowed = hosts(&["geo.example.com", ".trycloudflare.com", "[::1]"]);
        assert!(host_allowed(&host_domain("geo.example.com"), &allowed));
        assert!(host_allowed(&host_domain("GEO.Example.com:8443"), &allowed));
        assert!(host_allowed(&host_domain("calm-river.trycloudflare.com"), &allowed));
        assert!(host_allowed(&host_domain("trycloudflare.com"), &allowed));
        assert!(host_allowed(&host_domain("[::1]:8000"), &allowed));
        assert!(host_allowed(&host_domain("geo.example.com."), &allowed));
        assert!(!host_allowed(&host_domain("evil.example.com"), &allowed));
        assert!(!host_allowed(&host_domain("eviltrycloudflare.com"), &allowed));
        assert!(!host_allowed(&host_domain("geo.example.com/x"), &allowed));
        assert!(!host_allowed(&host_domain(""), &allowed));
        // An empty list rejects everything; `*` accepts everything.
        assert!(!host_allowed("geo.example.com", &[]));
        assert!(host_allowed("anything.test", &hosts(&["*"])));
    }
}
