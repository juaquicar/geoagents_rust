//! OAuth 2.1 authorization server of the MCP endpoint. Port of
//! agents_mcp/oauth.py and models.py.
//!
//! The connectors of the assistants (Claude.ai, ChatGPT) only accept a remote
//! MCP server by URL + OAuth, and Claude Code or MCP Inspector follow the
//! same flow. What they discover and use:
//!
//!   1. GET  /.well-known/oauth-protected-resource[/mcp]   (RFC 9728)
//!   2. GET  /.well-known/oauth-authorization-server       (RFC 8414)
//!   3. POST /mcp/oauth/register     dynamic client registration (RFC 7591)
//!   4. GET/POST /mcp/oauth/authorize   login + consent, code with PKCE
//!   5. POST /mcp/oauth/token        authorization_code | refresh_token
//!
//! Security rules:
//! - PKCE S256 is mandatory (neither `plain` nor a missing challenge).
//! - Codes are single use and short lived, bound to client, redirect_uri and challenge.
//! - redirect_uri is compared exactly; only https, or http on loopback.
//! - Secrets, codes and tokens are stored only as SHA-256 hashes and never logged.
//! - The token is bound to the requested resource (RFC 8707) and the refresh
//!   token rotates on every use: presenting a used one revokes all the tokens
//!   of the client for that user.
//! - Rate limits on registration, login and token.

use std::collections::HashMap;
use std::sync::Mutex;

use axum::extract::{Path, State};
use axum::http::header::{HeaderValue, SET_COOKIE};
use axum::http::{Method, StatusCode};
use axum::response::Response;
use base64::Engine;
use chrono::{DateTime, Duration, Utc};
use geoagents_common::models::User;
use geoagents_common::util::truncate_chars;
use rand::Rng;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use sqlx::PgPool;
use subtle::ConstantTimeEq;

use super::session;
use super::templates::{authorize_page, error_page, AuthorizePage};
use crate::auth::authenticate_password;
use crate::http::{client_ip, is_secure, public_origin};
use crate::resp::{self, form_get, with_header, HttpResult, Req};
use crate::AppState;

pub const OAUTH_SCOPE: &str = "geoagents";
pub const ACCESS_TOKEN_PREFIX: &str = "gat_";
pub const REFRESH_TOKEN_PREFIX: &str = "grt_";
pub const MCP_PATH: &str = "/mcp";
const AUTH_METHODS: [&str; 3] = ["none", "client_secret_post", "client_secret_basic"];

const REGISTER_RATE: u32 = 10; // registrations per IP and minute
const LOGIN_RATE: u32 = 10; // login attempts per IP and minute
const TOKEN_RATE: u32 = 60; // calls to /token per client and minute

const AUTHORIZE_PARAMS: [&str; 8] = [
    "response_type",
    "client_id",
    "redirect_uri",
    "state",
    "code_challenge",
    "code_challenge_method",
    "scope",
    "resource",
];

// ── Helpers ────────────────────────────────────────────────────────────────

pub fn hash_secret(raw: &str) -> String {
    hex::encode(Sha256::digest(raw.as_bytes()))
}

/// `secrets.token_urlsafe(n)`.
fn token_urlsafe(bytes: usize) -> String {
    let mut buffer = vec![0u8; bytes];
    rand::thread_rng().fill(&mut buffer[..]);
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(buffer)
}

/// Requests per key and minute, counted in the memory of the process.
#[derive(Default)]
pub struct RateLimiter {
    windows: Mutex<HashMap<String, (i64, u32)>>,
}

impl RateLimiter {
    /// Counts a request. False when the key spent its allowance of this minute.
    pub fn allow(&self, key: &str, limit: u32) -> bool {
        let minute = Utc::now().timestamp() / 60;
        let mut windows = self.windows.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if windows.len() > 10_000 {
            windows.retain(|_, (window, _)| *window == minute);
        }
        let entry = windows.entry(key.to_string()).or_insert((minute, 0));
        if entry.0 != minute {
            *entry = (minute, 0);
        }
        if entry.1 >= limit {
            return false;
        }
        entry.1 += 1;
        true
    }

    pub fn clear(&self) {
        self.windows.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).clear();
    }
}

fn cors(mut response: Response) -> Response {
    let headers = response.headers_mut();
    headers.insert("cache-control", HeaderValue::from_static("no-store"));
    headers.insert("pragma", HeaderValue::from_static("no-cache"));
    // No cookies involved: any origin may read the answer (MCP clients that
    // run in a browser, such as MCP Inspector).
    headers.insert("access-control-allow-origin", HeaderValue::from_static("*"));
    headers.insert(
        "access-control-allow-headers",
        HeaderValue::from_static("Authorization, Content-Type, MCP-Protocol-Version"),
    );
    headers.insert("access-control-allow-methods", HeaderValue::from_static("GET, POST, OPTIONS"));
    response
}

fn oauth_json(status: StatusCode, data: &Value) -> Response {
    cors(resp::json(status, data))
}

fn oauth_error(error: &str, description: &str, status: StatusCode) -> Response {
    oauth_json(status, &json!({"error": error, "error_description": description}))
}

fn not_allowed(allow: &str) -> Response {
    with_header(resp::empty(StatusCode::METHOD_NOT_ALLOWED), "allow", allow)
}

/// https is mandatory, except on loopback (native clients such as Claude Code).
pub fn valid_redirect_uri(uri: &Value) -> bool {
    let Some(uri) = uri.as_str() else { return false };
    if uri.is_empty() || uri.chars().count() > 500 {
        return false;
    }
    let Ok(parsed) = url::Url::parse(uri) else { return false };
    if parsed.fragment().is_some_and(|fragment| !fragment.is_empty()) {
        return false;
    }
    let host = parsed.host_str().unwrap_or("");
    match parsed.scheme() {
        "https" => !host.is_empty(),
        "http" => matches!(host, "127.0.0.1" | "localhost" | "[::1]"),
        _ => false,
    }
}

pub fn verify_pkce(code_verifier: Option<&str>, code_challenge: &str) -> bool {
    let Some(verifier) = code_verifier else { return false };
    if code_challenge.is_empty() || !(43..=128).contains(&verifier.chars().count()) || !verifier.is_ascii() {
        return false;
    }
    let expected = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));
    expected.as_bytes().ct_eq(code_challenge.as_bytes()).into()
}

pub fn same_resource(a: &str, b: &str) -> bool {
    a.trim_end_matches('/') == b.trim_end_matches('/')
}

/// 302 back to the client with the parameters (and `iss`) in the query.
fn redirect_with_params(origin: &str, redirect_uri: &str, params: Vec<(&str, String)>) -> Response {
    let mut query = form_urlencoded::Serializer::new(String::new());
    for (name, value) in &params {
        query.append_pair(name, value);
    }
    if !params.iter().any(|(name, _)| *name == "iss") {
        query.append_pair("iss", origin);
    }
    let has_query = url::Url::parse(redirect_uri).ok().and_then(|url| url.query().map(|q| !q.is_empty())).unwrap_or(false);
    let separator = if has_query { "&" } else { "?" };
    let location = format!("{redirect_uri}{separator}{}", query.finish());
    with_header(resp::html(StatusCode::FOUND, String::new()), "location", &location)
}

// ── Stored data ────────────────────────────────────────────────────────────

/// MCP client registered by Dynamic Client Registration (RFC 7591).
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct OAuthClient {
    pub id: i64,
    pub client_id: String,
    pub client_secret_hash: String,
    pub client_name: String,
    pub redirect_uris: Value,
    pub token_endpoint_auth_method: String,
    pub created_at: DateTime<Utc>,
}

impl OAuthClient {
    async fn by_client_id(pool: &PgPool, client_id: &str) -> sqlx::Result<Option<OAuthClient>> {
        sqlx::query_as(
            "SELECT id, client_id, client_secret_hash, client_name, redirect_uris, token_endpoint_auth_method, \
             created_at FROM oauth_clients WHERE client_id = $1",
        )
        .bind(client_id)
        .fetch_optional(pool)
        .await
    }

    fn allows_redirect(&self, uri: &str) -> bool {
        !uri.is_empty()
            && self.redirect_uris.as_array().is_some_and(|uris| uris.iter().any(|item| item.as_str() == Some(uri)))
    }

    fn verify_secret(&self, raw: Option<&str>) -> bool {
        if self.token_endpoint_auth_method == "none" {
            return true;
        }
        match raw {
            Some(raw) if !raw.is_empty() => {
                hash_secret(raw).as_bytes().ct_eq(self.client_secret_hash.as_bytes()).into()
            }
            _ => false,
        }
    }
}

/// Access + refresh pair of a user for a client.
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct OAuthToken {
    pub id: i64,
    pub client_id: i64,
    pub user_id: i64,
    pub scope: String,
    pub resource: String,
    pub access_expires_at: DateTime<Utc>,
    pub refresh_expires_at: DateTime<Utc>,
    pub revoked_at: Option<DateTime<Utc>>,
    pub last_used_at: Option<DateTime<Utc>>,
}

const TOKEN_COLUMNS: &str =
    "id, client_id, user_id, scope, resource, access_expires_at, refresh_expires_at, revoked_at, last_used_at";

/// Creates a token pair and returns `(access, refresh)` in plain text: the
/// only moment they exist outside the client.
async fn issue_token(
    state: &AppState,
    client_id: i64,
    user_id: i64,
    scope: &str,
    resource: &str,
) -> sqlx::Result<(String, String)> {
    let raw_access = format!("{ACCESS_TOKEN_PREFIX}{}", token_urlsafe(32));
    let raw_refresh = format!("{REFRESH_TOKEN_PREFIX}{}", token_urlsafe(32));
    let now = Utc::now();
    let settings = state.settings();
    sqlx::query(
        "INSERT INTO oauth_tokens (access_token_hash, refresh_token_hash, client_id, user_id, scope, resource, \
         access_expires_at, refresh_expires_at) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
    )
    .bind(hash_secret(&raw_access))
    .bind(hash_secret(&raw_refresh))
    .bind(client_id)
    .bind(user_id)
    .bind(scope)
    .bind(resource)
    .bind(now + Duration::seconds(settings.mcp_access_token_ttl_s))
    .bind(now + Duration::seconds(settings.mcp_refresh_token_ttl_s))
    .execute(state.db())
    .await?;
    Ok((raw_access, raw_refresh))
}

/// Valid token row and its user for a Bearer, or None. Never logs the token.
pub async fn resolve_access_token(state: &AppState, raw_token: &str) -> sqlx::Result<Option<(OAuthToken, User)>> {
    if raw_token.is_empty() {
        return Ok(None);
    }
    let sql = format!("SELECT {TOKEN_COLUMNS} FROM oauth_tokens WHERE access_token_hash = $1");
    let token: Option<OAuthToken> =
        sqlx::query_as(&sql).bind(hash_secret(raw_token)).fetch_optional(state.db()).await?;
    let Some(token) = token.filter(|token| token.revoked_at.is_none() && token.access_expires_at > Utc::now()) else {
        return Ok(None);
    };
    let Some(user) = User::get(state.db(), token.user_id).await? else { return Ok(None) };
    if !user.is_active {
        sqlx::query("UPDATE oauth_tokens SET revoked_at = now() WHERE id = $1 AND revoked_at IS NULL")
            .bind(token.id)
            .execute(state.db())
            .await?;
        return Ok(None);
    }
    Ok(Some((token, user)))
}

// ── Discovery metadata ─────────────────────────────────────────────────────

/// Answer of the endpoints that only read: 404 with the MCP server off, 405
/// for other methods.
fn metadata_guard(state: &AppState, req: &Req) -> Option<Response> {
    if !state.settings().mcp_enabled {
        return Some(resp::not_found_page());
    }
    (!matches!(req.method, Method::GET | Method::OPTIONS)).then(|| not_allowed("GET, OPTIONS"))
}

fn protected_resource(state: &AppState, req: &Req, resource_path: &str) -> Response {
    if let Some(response) = metadata_guard(state, req) {
        return response;
    }
    let origin = public_origin(state.settings(), &req.headers);
    let path = if resource_path.is_empty() { MCP_PATH.to_string() } else { format!("/{resource_path}") };
    oauth_json(
        StatusCode::OK,
        &json!({
            "resource": format!("{origin}{path}"),
            "resource_name": "GeoAgents MCP",
            "authorization_servers": [origin],
            "scopes_supported": [OAUTH_SCOPE],
            "bearer_methods_supported": ["header"],
        }),
    )
}

/// RFC 9728: tells which authorization server protects the MCP resource.
pub async fn protected_resource_metadata(State(state): State<AppState>, req: Req) -> Response {
    protected_resource(&state, &req, "")
}

pub async fn protected_resource_metadata_for(
    State(state): State<AppState>,
    Path(resource_path): Path<String>,
    req: Req,
) -> Response {
    protected_resource(&state, &req, &resource_path)
}

/// RFC 8414: endpoints and capabilities of the authorization server. Some
/// clients also try the route with the path of the resource at the end.
pub async fn authorization_server_metadata(State(state): State<AppState>, req: Req) -> Response {
    if let Some(response) = metadata_guard(&state, &req) {
        return response;
    }
    let origin = public_origin(state.settings(), &req.headers);
    oauth_json(
        StatusCode::OK,
        &json!({
            "issuer": origin,
            "authorization_endpoint": format!("{origin}/mcp/oauth/authorize"),
            "token_endpoint": format!("{origin}/mcp/oauth/token"),
            "registration_endpoint": format!("{origin}/mcp/oauth/register"),
            "scopes_supported": [OAUTH_SCOPE],
            "response_types_supported": ["code"],
            "response_modes_supported": ["query"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "token_endpoint_auth_methods_supported": AUTH_METHODS,
            "code_challenge_methods_supported": ["S256"],
            "authorization_response_iss_parameter_supported": true,
        }),
    )
}

// ── Dynamic client registration (RFC 7591) ─────────────────────────────────

pub async fn register(State(state): State<AppState>, req: Req) -> HttpResult {
    if !state.settings().mcp_enabled {
        return Ok(resp::not_found_page());
    }
    match req.method {
        Method::POST => {}
        Method::OPTIONS => return Ok(oauth_json(StatusCode::OK, &json!({}))),
        _ => return Ok(not_allowed("POST, OPTIONS")),
    }
    let ip = client_ip(state.settings(), &req.headers, req.peer);
    if !state.rate.allow(&format!("register:{ip}"), REGISTER_RATE) {
        return Ok(oauth_error("temporarily_unavailable", "Rate limit", StatusCode::TOO_MANY_REQUESTS));
    }
    let bad = |error: &str, description: &str| Ok(oauth_error(error, description, StatusCode::BAD_REQUEST));

    let body: Value = if req.body.is_empty() {
        json!({})
    } else {
        match serde_json::from_slice(&req.body) {
            Ok(body) => body,
            Err(_) => return bad("invalid_client_metadata", "Invalid JSON"),
        }
    };
    let Some(body) = body.as_object() else {
        return bad("invalid_client_metadata", "The JSON body must be an object");
    };

    let redirect_uris = match body.get("redirect_uris") {
        Some(Value::Array(uris)) if !uris.is_empty() => uris.clone(),
        _ => return bad("invalid_redirect_uri", "redirect_uris is required"),
    };
    if redirect_uris.len() > 5 {
        return bad("invalid_redirect_uri", "Too many redirect_uris");
    }
    for uri in &redirect_uris {
        if !valid_redirect_uri(uri) {
            let shown = truncate_chars(&resp::py_str(uri), 80);
            return bad("invalid_redirect_uri", &format!("Invalid redirect_uri: {shown}"));
        }
    }
    let auth_method = match body.get("token_endpoint_auth_method") {
        Some(value) if geoagents_common::util::truthy(value) => resp::py_str(value),
        _ => "none".to_string(),
    };
    if !AUTH_METHODS.contains(&auth_method.as_str()) {
        return bad("invalid_client_metadata", "Unsupported token_endpoint_auth_method");
    }

    let client_id = format!("gac_{}", token_urlsafe(18));
    let client_name = truncate_chars(&resp::py_str_or_empty(body.get("client_name")), 200);
    let raw_secret = (auth_method != "none").then(|| token_urlsafe(32));
    let created_at: DateTime<Utc> = sqlx::query_scalar(
        "INSERT INTO oauth_clients (client_id, client_secret_hash, client_name, redirect_uris, \
         token_endpoint_auth_method) VALUES ($1, $2, $3, $4, $5) RETURNING created_at",
    )
    .bind(&client_id)
    .bind(raw_secret.as_deref().map(hash_secret).unwrap_or_default())
    .bind(&client_name)
    .bind(Value::Array(redirect_uris.clone()))
    .bind(&auth_method)
    .fetch_one(state.db())
    .await?;
    tracing::info!("MCP OAuth: client {client_id} registered ({auth_method})");

    let mut response = json!({
        "client_id": client_id,
        "client_id_issued_at": created_at.timestamp(),
        "redirect_uris": redirect_uris,
        "token_endpoint_auth_method": auth_method,
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "scope": OAUTH_SCOPE,
    });
    if !client_name.is_empty() {
        response["client_name"] = json!(client_name);
    }
    if let Some(secret) = raw_secret {
        response["client_secret"] = json!(secret);
        response["client_secret_expires_at"] = json!(0);
    }
    Ok(oauth_json(StatusCode::CREATED, &response))
}

// ── Authorization: login + consent ─────────────────────────────────────────

struct AuthorizeRequest {
    client: OAuthClient,
    redirect_uri: String,
    state: String,
    code_challenge: String,
    resource: String,
}

enum Parsed {
    Ok(AuthorizeRequest),
    /// The client can be told: back to its redirect_uri with the error.
    Redirect { redirect_uri: String, error: &'static str, description: &'static str },
    /// The client or its redirect_uri cannot be trusted: nothing is
    /// redirected anywhere, the error is shown on screen.
    Fatal(&'static str),
}

async fn parse_authorize_request(pool: &PgPool, get: &(dyn Fn(&str) -> String + Sync)) -> sqlx::Result<Parsed> {
    let client_id = get("client_id");
    let redirect_uri = get("redirect_uri");
    if client_id.is_empty() || redirect_uri.is_empty() {
        return Ok(Parsed::Fatal("client_id or redirect_uri is missing."));
    }
    let Some(client) = OAuthClient::by_client_id(pool, &client_id).await? else {
        return Ok(Parsed::Fatal("Unknown client_id."));
    };
    if !client.allows_redirect(&redirect_uri) {
        return Ok(Parsed::Fatal("redirect_uri does not match the one registered for this client."));
    }
    let redirect = |error, description| Ok(Parsed::Redirect { redirect_uri: redirect_uri.clone(), error, description });
    if get("response_type") != "code" {
        return redirect("unsupported_response_type", "Only response_type=code");
    }
    if get("code_challenge").is_empty() {
        return redirect("invalid_request", "PKCE is required (code_challenge)");
    }
    let method = get("code_challenge_method");
    if (if method.is_empty() { "plain" } else { method.as_str() }) != "S256" {
        return redirect("invalid_request", "code_challenge_method must be S256");
    }
    Ok(Parsed::Ok(AuthorizeRequest {
        client,
        redirect_uri,
        state: get("state"),
        code_challenge: get("code_challenge"),
        resource: get("resource"),
    }))
}

/// The user of the session cookie, if it is still valid.
async fn session_user(state: &AppState, req: &Req) -> sqlx::Result<Option<User>> {
    let Some(value) = session::cookie(&req.headers, session::SESSION_COOKIE) else { return Ok(None) };
    let Some(user_id) = session::session_user_id(&value) else { return Ok(None) };
    let user = User::get(state.db(), user_id).await?;
    Ok(user.filter(|user| user.is_active && session::session_matches(&state.settings().secret_key, &value, user)))
}

fn never_cache(mut response: Response) -> Response {
    response.headers_mut().insert(
        "cache-control",
        HeaderValue::from_static("max-age=0, no-cache, no-store, must-revalidate, private"),
    );
    response
}

pub async fn authorize(State(state): State<AppState>, req: Req) -> HttpResult {
    if !state.settings().mcp_enabled {
        return Ok(resp::not_found_page());
    }
    let is_post = match req.method {
        Method::GET => false,
        Method::POST => true,
        _ => return Ok(not_allowed("GET, POST")),
    };
    let settings = state.settings();
    let secret = &settings.secret_key;
    let source = if is_post { req.form() } else { req.query.clone() };
    let get = |name: &str| form_get(&source, name).unwrap_or("").to_string();
    let params: Vec<(&str, String)> = AUTHORIZE_PARAMS.iter().map(|name| (*name, get(name))).collect();

    let mut user = session_user(&state, &req).await?;
    let browser_cookie = session::cookie(&req.headers, session::CSRF_COOKIE).filter(|value| !value.is_empty());

    // What Django's CSRF protection did: a POST must come from a form this
    // server rendered for this browser, user and authorization request.
    if is_post {
        let valid = browser_cookie.as_deref().is_some_and(|browser| {
            session::form_token_valid(secret, &get("form_token"), browser, user.as_ref().map(|u| u.id), &params)
        });
        if !valid {
            return Ok(never_cache(resp::forbidden_page(
                "The form is not valid or has expired. Start the connection again from your MCP client.",
            )));
        }
    }

    let origin = public_origin(settings, &req.headers);
    let ctx = match parse_authorize_request(state.db(), &get).await? {
        Parsed::Fatal(message) => {
            return Ok(never_cache(resp::html(StatusCode::BAD_REQUEST, error_page(message))));
        }
        Parsed::Redirect { redirect_uri, error, description } => {
            let mut back = vec![("error", error.to_string()), ("error_description", description.to_string())];
            if !get("state").is_empty() {
                back.push(("state", get("state")));
            }
            return Ok(never_cache(redirect_with_params(&origin, &redirect_uri, back)));
        }
        Parsed::Ok(ctx) => ctx,
    };

    let secure = !settings.debug || is_secure(settings, &req.headers);
    let mut cookies: Vec<String> = Vec::new();
    let action = if is_post { get("action") } else { String::new() };
    let mut login_error = "";
    match action.as_str() {
        "login" => {
            let ip = client_ip(settings, &req.headers, req.peer);
            if !state.rate.allow(&format!("login:{ip}"), LOGIN_RATE) {
                login_error = "Too many attempts. Wait a minute.";
            } else {
                match authenticate_password(&state, &get("username"), &get("password")).await? {
                    Some(logged_in) => {
                        // Read again: a login can upgrade the stored hash,
                        // and the session is bound to it.
                        let logged_in = User::get(state.db(), logged_in.id).await?.unwrap_or(logged_in);
                        cookies.push(session::set_cookie(
                            session::SESSION_COOKIE,
                            &session::session_value(secret, &logged_in),
                            session::SESSION_TTL_S,
                            secure,
                        ));
                        user = Some(logged_in);
                    }
                    None => login_error = "Wrong username or password.",
                }
            }
        }
        "logout" => {
            cookies.push(session::set_cookie(session::SESSION_COOKIE, "", 0, secure));
            user = None;
        }
        _ => {}
    }

    let finish = |mut response: Response, cookies: &[String]| {
        for cookie in cookies {
            if let Ok(value) = HeaderValue::from_str(cookie) {
                response.headers_mut().append(SET_COOKIE, value);
            }
        }
        never_cache(response)
    };

    let decided = user.as_ref().filter(|_| action == "decide");
    let Some(user) = decided else {
        // Login or consent page, with a form token for whoever is logged in now.
        let browser = match browser_cookie {
            Some(browser) => browser,
            None => {
                let browser = session::random_token();
                cookies.push(session::set_cookie(session::CSRF_COOKIE, &browser, 365 * 24 * 3600, secure));
                browser
            }
        };
        let form_token = session::form_token(secret, &browser, user.as_ref().map(|u| u.id), &params);
        let redirect_hostname = url::Url::parse(&ctx.redirect_uri)
            .ok()
            .and_then(|url| url.host_str().map(str::to_string))
            .unwrap_or_default();
        let page = authorize_page(&AuthorizePage {
            client_name: if ctx.client.client_name.is_empty() { "MCP client" } else { &ctx.client.client_name },
            redirect_hostname: &redirect_hostname,
            params: &params,
            form_token: &form_token,
            login_error,
            username: user.as_ref().map(|user| user.username.as_str()),
        });
        return Ok(finish(resp::html(StatusCode::OK, page), &cookies));
    };

    let back = |mut params: Vec<(&str, String)>| {
        if !ctx.state.is_empty() {
            params.push(("state", ctx.state.clone()));
        }
        redirect_with_params(&origin, &ctx.redirect_uri, params)
    };
    if get("decision") != "allow" {
        let denied = back(vec![
            ("error", "access_denied".to_string()),
            ("error_description", "The user denied access.".to_string()),
        ]);
        return Ok(finish(denied, &cookies));
    }

    let raw_code = token_urlsafe(32);
    sqlx::query(
        "INSERT INTO oauth_codes (code_hash, client_id, user_id, redirect_uri, code_challenge, scope, resource, \
         expires_at) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
    )
    .bind(hash_secret(&raw_code))
    .bind(ctx.client.id)
    .bind(user.id)
    .bind(&ctx.redirect_uri)
    .bind(&ctx.code_challenge)
    .bind(OAUTH_SCOPE)
    .bind(&ctx.resource)
    .bind(Utc::now() + Duration::seconds(settings.mcp_code_ttl_s))
    .execute(state.db())
    .await?;
    tracing::info!("MCP OAuth: code issued client={} user={}", ctx.client.client_id, user.id);
    Ok(finish(back(vec![("code", raw_code)]), &cookies))
}

// ── Token ──────────────────────────────────────────────────────────────────

async fn authenticate_client(
    state: &AppState,
    req: &Req,
    form: &[(String, String)],
) -> sqlx::Result<Result<OAuthClient, Response>> {
    let unauthorized = |description: &str| Ok(Err(oauth_error("invalid_client", description, StatusCode::UNAUTHORIZED)));
    let mut client_id = form_get(form, "client_id").unwrap_or("").to_string();
    let mut client_secret = form_get(form, "client_secret").unwrap_or("").to_string();

    let header = req.header("authorization");
    if header.len() >= 6 && header[..6].eq_ignore_ascii_case("basic ") {
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(header[6..].trim())
            .ok()
            .and_then(|bytes| String::from_utf8(bytes).ok());
        let Some(decoded) = decoded else { return unauthorized("Malformed Basic auth") };
        let (basic_id, basic_secret) = decoded.split_once(':').unwrap_or((decoded.as_str(), ""));
        if client_id.is_empty() {
            client_id = basic_id.to_string();
        }
        if client_secret.is_empty() {
            client_secret = basic_secret.to_string();
        }
    }
    if client_id.is_empty() {
        return unauthorized("client_id is required");
    }
    match OAuthClient::by_client_id(state.db(), &client_id).await? {
        Some(client) if client.verify_secret(Some(&client_secret)) => Ok(Ok(client)),
        _ => unauthorized("Client authentication failed"),
    }
}

fn token_response(state: &AppState, raw_access: &str, raw_refresh: &str, scope: &str) -> Response {
    oauth_json(
        StatusCode::OK,
        &json!({
            "access_token": raw_access,
            "token_type": "Bearer",
            "expires_in": state.settings().mcp_access_token_ttl_s,
            "refresh_token": raw_refresh,
            "scope": scope,
        }),
    )
}

fn invalid_grant(description: &str) -> Response {
    oauth_error("invalid_grant", description, StatusCode::BAD_REQUEST)
}

/// Passing cleanup: what expired long ago is of no use, not even for auditing.
async fn purge_expired(pool: &PgPool) -> sqlx::Result<()> {
    sqlx::query("DELETE FROM oauth_codes WHERE expires_at < now() - interval '1 day'").execute(pool).await?;
    sqlx::query("DELETE FROM oauth_tokens WHERE refresh_expires_at < now() - interval '7 days'")
        .execute(pool)
        .await?;
    Ok(())
}

#[derive(sqlx::FromRow)]
struct CodeRow {
    client_id: i64,
    user_id: i64,
    redirect_uri: String,
    code_challenge: String,
    scope: String,
    resource: String,
}

async fn grant_authorization_code(state: &AppState, client: &OAuthClient, form: &[(String, String)]) -> HttpResult {
    let raw_code = form_get(form, "code").unwrap_or("");
    if raw_code.is_empty() {
        return Ok(oauth_error("invalid_request", "code is required", StatusCode::BAD_REQUEST));
    }
    // Single use: the code is consumed, atomically, before any other check.
    let code: Option<CodeRow> = sqlx::query_as(
        "UPDATE oauth_codes SET consumed_at = now() WHERE code_hash = $1 AND consumed_at IS NULL \
         AND expires_at > now() RETURNING client_id, user_id, redirect_uri, code_challenge, scope, resource",
    )
    .bind(hash_secret(raw_code))
    .fetch_optional(state.db())
    .await?;
    let Some(code) = code else {
        return Ok(invalid_grant("Invalid, expired or already used code"));
    };

    if code.client_id != client.id {
        return Ok(invalid_grant("The code does not belong to this client"));
    }
    if Some(code.redirect_uri.as_str()) != form_get(form, "redirect_uri") {
        return Ok(invalid_grant("redirect_uri does not match"));
    }
    if !verify_pkce(form_get(form, "code_verifier"), &code.code_challenge) {
        return Ok(invalid_grant("Invalid PKCE code_verifier"));
    }
    let user = User::get(state.db(), code.user_id).await?;
    if !user.is_some_and(|user| user.is_active) {
        return Ok(invalid_grant("The user is disabled"));
    }

    purge_expired(state.db()).await?;
    let (raw_access, raw_refresh) = issue_token(state, client.id, code.user_id, &code.scope, &code.resource).await?;
    sqlx::query("UPDATE oauth_clients SET last_used_at = now() WHERE id = $1")
        .bind(client.id)
        .execute(state.db())
        .await?;
    tracing::info!("MCP OAuth: access token issued client={} user={}", client.client_id, code.user_id);
    Ok(token_response(state, &raw_access, &raw_refresh, &code.scope))
}

async fn grant_refresh_token(state: &AppState, client: &OAuthClient, form: &[(String, String)]) -> HttpResult {
    let raw_refresh = form_get(form, "refresh_token").unwrap_or("");
    if raw_refresh.is_empty() {
        return Ok(oauth_error("invalid_request", "refresh_token is required", StatusCode::BAD_REQUEST));
    }
    let sql = format!("SELECT {TOKEN_COLUMNS} FROM oauth_tokens WHERE refresh_token_hash = $1");
    let old: Option<OAuthToken> = sqlx::query_as(&sql).bind(hash_secret(raw_refresh)).fetch_optional(state.db()).await?;
    let Some(old) = old.filter(|old| old.client_id == client.id) else {
        return Ok(invalid_grant("Invalid refresh_token"));
    };
    // A refresh token already rotated that shows up again is a sign of
    // theft: the whole family of tokens of this client for the user is cut.
    let revoke_family = || async {
        let revoked = sqlx::query(
            "UPDATE oauth_tokens SET revoked_at = now() WHERE client_id = $1 AND user_id = $2 AND revoked_at IS NULL",
        )
        .bind(client.id)
        .bind(old.user_id)
        .execute(state.db())
        .await?
        .rows_affected();
        tracing::warn!(
            "MCP OAuth: reused refresh token client={} user={}; {revoked} tokens revoked",
            client.client_id,
            old.user_id
        );
        Ok::<Response, sqlx::Error>(invalid_grant("refresh_token already used"))
    };
    if old.revoked_at.is_some() {
        return Ok(revoke_family().await?);
    }
    if old.refresh_expires_at <= Utc::now() {
        return Ok(invalid_grant("Expired refresh_token"));
    }
    // Rotation: only the request that revokes the old token gets a new pair.
    let rotated = sqlx::query("UPDATE oauth_tokens SET revoked_at = now() WHERE id = $1 AND revoked_at IS NULL")
        .bind(old.id)
        .execute(state.db())
        .await?
        .rows_affected();
    if rotated == 0 {
        return Ok(revoke_family().await?);
    }
    let user = User::get(state.db(), old.user_id).await?;
    if !user.is_some_and(|user| user.is_active) {
        return Ok(invalid_grant("The user is disabled"));
    }
    let (raw_access, new_refresh) = issue_token(state, client.id, old.user_id, &old.scope, &old.resource).await?;
    Ok(token_response(state, &raw_access, &new_refresh, &old.scope))
}

pub async fn token(State(state): State<AppState>, req: Req) -> HttpResult {
    if !state.settings().mcp_enabled {
        return Ok(resp::not_found_page());
    }
    match req.method {
        Method::POST => {}
        Method::OPTIONS => return Ok(oauth_json(StatusCode::OK, &json!({}))),
        _ => return Ok(not_allowed("POST, OPTIONS")),
    }
    let form = req.form();
    let client = match authenticate_client(&state, &req, &form).await? {
        Ok(client) => client,
        Err(response) => return Ok(response),
    };
    if !state.rate.allow(&format!("token:{}", client.client_id), TOKEN_RATE) {
        return Ok(oauth_error("temporarily_unavailable", "Rate limit", StatusCode::TOO_MANY_REQUESTS));
    }
    match form_get(&form, "grant_type") {
        Some("authorization_code") => grant_authorization_code(&state, &client, &form).await,
        Some("refresh_token") => grant_refresh_token(&state, &client, &form).await,
        other => Ok(oauth_error(
            "unsupported_grant_type",
            &format!("Unsupported grant_type: {}", other.unwrap_or("None")),
            StatusCode::BAD_REQUEST,
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redirect_uris_need_https_or_loopback() {
        for good in [
            "https://claude.ai/api/mcp/auth_callback",
            "http://127.0.0.1:5555/cb",
            "http://localhost/cb",
            "http://[::1]:8080/cb",
            "https://x.example.com/cb?a=1",
        ] {
            assert!(valid_redirect_uri(&json!(good)), "{good}");
        }
        let long = format!("https://x.example.com/{}", "a".repeat(500));
        for bad in [
            json!("http://evil.example.com/cb"),
            json!("https://x.example.com/cb#frag"),
            json!("ftp://x.example.com/cb"),
            json!("javascript:alert(1)"),
            json!("/relative"),
            json!(""),
            json!(5),
            json!(null),
            json!(long),
        ] {
            assert!(!valid_redirect_uri(&bad), "{bad}");
        }
    }

    #[test]
    fn pkce_checks_the_s256_challenge() {
        let verifier = "v".repeat(64);
        let challenge = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));
        assert!(verify_pkce(Some(&verifier), &challenge));
        assert!(!verify_pkce(Some(&"w".repeat(64)), &challenge));
        assert!(!verify_pkce(None, &challenge));
        assert!(!verify_pkce(Some("short"), &challenge));
        assert!(!verify_pkce(Some(&"v".repeat(129)), &challenge));
        assert!(!verify_pkce(Some(&verifier), ""));
        assert!(!verify_pkce(Some(&"ñ".repeat(50)), &challenge));
    }

    #[test]
    fn rate_limiter_counts_per_key() {
        let limiter = RateLimiter::default();
        assert!((0..3).all(|_| limiter.allow("a", 3)));
        assert!(!limiter.allow("a", 3));
        assert!(limiter.allow("b", 3));
        limiter.clear();
        assert!(limiter.allow("a", 3));
    }

    #[test]
    fn redirects_carry_the_parameters_and_the_issuer() {
        let response = redirect_with_params(
            "https://gis.example.com",
            "https://claude.ai/cb",
            vec![("code", "a b&c".to_string()), ("state", "st-1".to_string())],
        );
        assert_eq!(response.status(), StatusCode::FOUND);
        assert_eq!(
            response.headers()["location"],
            "https://claude.ai/cb?code=a+b%26c&state=st-1&iss=https%3A%2F%2Fgis.example.com"
        );
        let response = redirect_with_params("http://x", "https://claude.ai/cb?k=1", vec![("error", "e".to_string())]);
        assert!(response.headers()["location"].to_str().unwrap().starts_with("https://claude.ai/cb?k=1&error=e&iss="));
        assert!(same_resource("http://x/mcp/", "http://x/mcp"));
        assert!(!same_resource("http://x/mcp", "http://y/mcp"));
        assert_eq!(hash_secret("abc").len(), 64);
    }
}
