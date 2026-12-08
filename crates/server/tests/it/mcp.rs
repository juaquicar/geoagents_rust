//! MCP server: the whole OAuth 2.1 flow and the tools over the agents of the
//! user. Port of tests/test_mcp.py.

use std::collections::HashMap;

use axum::http::StatusCode;
use axum::Router;
use base64::Engine as _;
use geoagents_common::models::{Agent, User};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::common::{form_urlencoded_pairs, Browser, Call, Harness, Response, HOST};

const REDIRECT: &str = "https://claude.ai/api/mcp/auth_callback";
const RESOURCE: &str = "http://localhost/mcp";

fn verifier() -> String {
    "v".repeat(64)
}

fn challenge() -> String {
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(Sha256::digest(verifier().as_bytes()))
}

struct Mcp {
    h: Harness,
    user: User,
    /// API token of `user`.
    token: String,
    agent: Agent,
    private: Agent,
    other: User,
    browser: Browser,
}

fn location_query(response: &Response) -> HashMap<String, String> {
    let location = url::Url::parse(response.header("location")).expect("a Location header");
    location.query_pairs().into_owned().collect()
}

impl Mcp {
    async fn new() -> Option<Mcp> {
        Mcp::with(false).await
    }

    async fn with(real_tools: bool) -> Option<Mcp> {
        let h = Harness::with(real_tools, |_| {}).await?;
        let (user, token) = h.user("ana", false).await;
        let (other, _) = h.user("luis", false).await;
        let agent = h
            .agent(
                "red",
                Some(user.id),
                json!({
                    "tool_allowlist": ["utils.ping", "utils.now"],
                    "gis_layers_catalog": [{"name": "tramos", "table": "tramos", "geometry_kind": "line",
                                            "fields": ["id", "tipo"], "field_values": {"tipo": ["a", "b"]}}],
                }),
            )
            .await;
        let private = h.agent("ajeno", Some(other.id), json!({})).await;
        Some(Mcp { h, user, token, agent, private, other, browser: Browser::default() })
    }

    fn app(&self) -> &Router {
        &self.h.app
    }

    // ── OAuth ──
    async fn register(&self, extra: Value) -> Response {
        let mut body = json!({"client_name": format!("Claude {}", self.h.tag), "redirect_uris": [REDIRECT]});
        for (key, value) in extra.as_object().into_iter().flatten() {
            body[key] = value.clone();
        }
        Call::post("/mcp/oauth/register").json(body).send(self.app()).await
    }

    async fn client_id(&self) -> String {
        self.register(json!({})).await.json()["client_id"].as_str().unwrap().to_string()
    }

    fn authorize_params(&self, client_id: &str, changes: &[(&str, &str)]) -> Vec<(String, String)> {
        let mut params: Vec<(String, String)> = [
            ("response_type", "code"),
            ("client_id", client_id),
            ("redirect_uri", REDIRECT),
            ("state", "st-1"),
            ("code_challenge", &challenge()),
            ("code_challenge_method", "S256"),
            ("resource", RESOURCE),
        ]
        .iter()
        .map(|(name, value)| (name.to_string(), value.to_string()))
        .collect();
        for (name, value) in changes {
            params.retain(|(key, _)| key != name);
            params.push((name.to_string(), value.to_string()));
        }
        params
    }

    async fn authorize_page(&mut self, params: &[(String, String)]) -> Response {
        let pairs: Vec<(&str, &str)> = params.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        let path = format!("/mcp/oauth/authorize?{}", form_urlencoded_pairs(&pairs));
        let app = self.h.app.clone();
        self.browser.send(&app, Call::get(&path)).await
    }

    /// Loads the page and posts its form with the given fields.
    async fn post_form(&mut self, params: &[(String, String)], fields: &[(&str, &str)]) -> Response {
        let page = self.authorize_page(params).await.text();
        let marker = "name=\"form_token\" value=\"";
        let start = page.find(marker).unwrap_or_else(|| panic!("no form in the page: {page}")) + marker.len();
        let form_token = page[start..].split('"').next().unwrap().to_string();
        self.post_raw(params, fields, Some(&form_token)).await
    }

    async fn post_raw(&mut self, params: &[(String, String)], fields: &[(&str, &str)], form_token: Option<&str>) -> Response {
        let mut pairs: Vec<(&str, &str)> = params.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        pairs.extend_from_slice(fields);
        if let Some(form_token) = form_token {
            pairs.push(("form_token", form_token));
        }
        let app = self.h.app.clone();
        self.browser.send(&app, Call::post("/mcp/oauth/authorize").form(&pairs)).await
    }

    async fn login(&mut self, params: &[(String, String)]) -> Response {
        let username = self.user.username.clone();
        self.post_form(params, &[("action", "login"), ("username", &username), ("password", "pw-ana-1")]).await
    }

    async fn get_code(&mut self, client_id: &str) -> String {
        let params = self.authorize_params(client_id, &[]);
        self.login(&params).await;
        let response = self.post_form(&params, &[("action", "decide"), ("decision", "allow")]).await;
        assert_eq!(response.status, StatusCode::FOUND, "{}", response.text());
        location_query(&response)["code"].clone()
    }

    async fn exchange(&self, client_id: &str, code: &str, code_verifier: &str) -> Response {
        Call::post("/mcp/oauth/token")
            .form(&[
                ("grant_type", "authorization_code"),
                ("client_id", client_id),
                ("code", code),
                ("redirect_uri", REDIRECT),
                ("code_verifier", code_verifier),
            ])
            .send(self.app())
            .await
    }

    async fn refresh(&self, client_id: &str, token: &str) -> Response {
        Call::post("/mcp/oauth/token")
            .form(&[("grant_type", "refresh_token"), ("client_id", client_id), ("refresh_token", token)])
            .send(self.app())
            .await
    }

    async fn access_token(&mut self) -> Value {
        let client_id = self.client_id().await;
        let code = self.get_code(&client_id).await;
        self.exchange(&client_id, &code, &verifier()).await.json()
    }

    // ── MCP ──
    async fn rpc_on(&self, app: &Router, method: &str, params: Value, token: Option<&str>) -> Response {
        let call = Call::post("/mcp").json(json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}));
        match token {
            Some(token) => call.bearer(token).send(app).await,
            None => call.send(app).await,
        }
    }

    async fn rpc(&self, method: &str, params: Value, token: Option<&str>) -> Response {
        self.rpc_on(self.app(), method, params, token).await
    }

    async fn ping(&self, token: &str) -> StatusCode {
        self.rpc("ping", json!({}), Some(token)).await.status
    }

    async fn tool_on(&self, app: &Router, name: &str, arguments: Value) -> Value {
        let params = json!({"name": name, "arguments": arguments});
        let response = self.rpc_on(app, "tools/call", params, Some(&self.token)).await;
        assert_eq!(response.status, StatusCode::OK, "{}", response.text());
        response.json()["result"].clone()
    }

    async fn tool(&self, name: &str, arguments: Value) -> Value {
        self.tool_on(self.app(), name, arguments).await
    }
}

// ── OAuth flow ─────────────────────────────────────────────────────────────

#[tokio::test]
async fn discovery_points_to_this_server() {
    let Some(t) = Mcp::new().await else { return };
    let resource = Call::get("/.well-known/oauth-protected-resource/mcp").send(t.app()).await;
    assert_eq!(resource.header("access-control-allow-origin"), "*");
    let resource = resource.json();
    assert_eq!(resource["resource"], RESOURCE);
    assert_eq!(resource["authorization_servers"], json!(["http://localhost"]));
    let server = Call::get("/.well-known/oauth-authorization-server").send(t.app()).await.json();
    assert_eq!(server["issuer"], "http://localhost");
    assert_eq!(server["code_challenge_methods_supported"], json!(["S256"]));
    assert!(server["registration_endpoint"].as_str().unwrap().ends_with("/mcp/oauth/register"));
    // Some clients append the path of the resource.
    let suffixed = Call::get("/.well-known/oauth-authorization-server/mcp").send(t.app()).await;
    assert_eq!(suffixed.json()["issuer"], "http://localhost");

    let public = t.h.app_with(|s| s.public_base_url = "https://gis.example.com".into());
    let resource = Call::get("/.well-known/oauth-protected-resource").send(&public).await.json();
    assert_eq!(resource["resource"], "https://gis.example.com/mcp");
    t.h.cleanup().await;
}

#[tokio::test]
async fn unauthenticated_request_tells_the_client_where_to_start() {
    let Some(t) = Mcp::new().await else { return };
    let response = t.rpc("initialize", json!({}), None).await;
    assert_eq!(response.status, StatusCode::UNAUTHORIZED);
    let header = response.header("www-authenticate");
    assert!(
        header.contains("resource_metadata=\"http://localhost/.well-known/oauth-protected-resource/mcp\""),
        "{header}"
    );
    assert_eq!(response.json()["error"]["code"], -32001);
    assert_eq!(t.ping("gat_nope").await, StatusCode::UNAUTHORIZED);
    assert_eq!(t.ping("not-an-api-token").await, StatusCode::UNAUTHORIZED);
    assert_eq!(Call::get("/mcp").send(t.app()).await.status, StatusCode::METHOD_NOT_ALLOWED);
    t.h.cleanup().await;
}

#[tokio::test]
async fn registration_validates_redirect_uris() {
    let Some(t) = Mcp::new().await else { return };
    let ok = t.register(json!({})).await;
    assert_eq!(ok.status, StatusCode::CREATED);
    assert_eq!(ok.header("cache-control"), "no-store");
    let ok = ok.json();
    assert!(ok.get("client_secret").is_none());
    assert!(ok["client_id"].as_str().unwrap().starts_with("gac_"));
    assert_eq!(ok["token_endpoint_auth_method"], "none");
    assert_eq!(t.register(json!({"redirect_uris": ["http://127.0.0.1:5555/cb"]})).await.status, StatusCode::CREATED);
    for bad in [json!(["http://evil.example.com/cb"]), json!(["https://x.example.com/cb#frag"]), json!([]), json!("nope")] {
        let response = t.register(json!({"redirect_uris": bad})).await;
        assert_eq!(response.status, StatusCode::BAD_REQUEST, "{bad}");
        assert_eq!(response.json()["error"], "invalid_redirect_uri");
    }
    let bad_json = Call::post("/mcp/oauth/register").raw("application/json", "{nope").send(t.app()).await;
    assert_eq!(bad_json.json()["error"], "invalid_client_metadata");

    // Only the hash of a client secret is stored.
    let secret = t.register(json!({"token_endpoint_auth_method": "client_secret_post"})).await.json();
    let stored: String = sqlx::query_scalar("SELECT client_secret_hash FROM oauth_clients WHERE client_id = $1")
        .bind(secret["client_id"].as_str().unwrap())
        .fetch_one(t.h.db())
        .await
        .unwrap();
    assert_eq!(stored.len(), 64);
    assert_ne!(stored, secret["client_secret"].as_str().unwrap());
    assert_eq!(secret["client_secret_expires_at"], 0);
    t.h.cleanup().await;
}

#[tokio::test]
async fn full_flow_login_consent_token_and_call() {
    let Some(mut t) = Mcp::new().await else { return };
    let client_id = t.client_id().await;
    let params = t.authorize_params(&client_id, &[]);

    let page = t.authorize_page(&params).await;
    assert_eq!(page.status, StatusCode::OK);
    assert!(page.text().contains("Sign in to connect"));
    assert!(page.header("cache-control").contains("no-store"));
    assert_eq!(page.header("x-frame-options"), "DENY");
    let username = t.user.username.clone();
    let wrong = t.post_form(&params, &[("action", "login"), ("username", &username), ("password", "bad")]).await;
    assert!(wrong.text().contains("Wrong username or password"));
    let consent = t.login(&params).await;
    assert!(consent.text().contains("Allow access?"), "{}", consent.text());
    assert!(consent.text().contains("claude.ai"));

    let response = t.post_form(&params, &[("action", "decide"), ("decision", "allow")]).await;
    assert_eq!(response.status, StatusCode::FOUND);
    assert!(response.header("location").starts_with(REDIRECT));
    let query = location_query(&response);
    assert_eq!((query["state"].as_str(), query["iss"].as_str()), ("st-1", "http://localhost"));

    let tokens = t.exchange(&client_id, &query["code"], &verifier()).await;
    assert_eq!(tokens.status, StatusCode::OK, "{}", tokens.text());
    let tokens = tokens.json();
    assert_eq!(tokens["token_type"], "Bearer");
    assert_eq!(tokens["scope"], "geoagents");
    let access = tokens["access_token"].as_str().unwrap();
    assert!(access.starts_with("gat_"));
    assert!(tokens["refresh_token"].as_str().unwrap().starts_with("grt_"));
    let stored: Vec<(String, String, String)> = sqlx::query_as(
        "SELECT access_token_hash, refresh_token_hash, resource FROM oauth_tokens WHERE user_id = $1",
    )
    .bind(t.user.id)
    .fetch_all(t.h.db())
    .await
    .unwrap();
    assert_eq!(stored.len(), 1);
    assert_eq!(stored[0].2, RESOURCE);
    assert!(stored[0].0 != access && stored[0].1 != tokens["refresh_token"].as_str().unwrap());

    let init = t.rpc("initialize", json!({"protocolVersion": "2025-06-18"}), Some(access)).await.json();
    assert_eq!(init["result"]["serverInfo"]["name"], "geoagents");
    assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
    let init = t.rpc("initialize", json!({"protocolVersion": "1999-01-01"}), Some(access)).await.json();
    assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
    t.h.cleanup().await;
}

#[tokio::test]
async fn denying_goes_back_with_an_error_and_no_code() {
    let Some(mut t) = Mcp::new().await else { return };
    let client_id = t.client_id().await;
    let params = t.authorize_params(&client_id, &[]);
    t.login(&params).await;
    let response = t.post_form(&params, &[("action", "decide"), ("decision", "deny")]).await;
    let query = location_query(&response);
    assert_eq!(query["error"], "access_denied");
    assert!(!query.contains_key("code"));
    t.h.cleanup().await;
}

#[tokio::test]
async fn consent_needs_a_login_and_a_form_token() {
    let Some(mut t) = Mcp::new().await else { return };
    let client_id = t.client_id().await;
    let params = t.authorize_params(&client_id, &[]);
    let decide = [("action", "decide"), ("decision", "allow")];
    // Without a session, «allow» issues nothing: it asks for the login again.
    assert!(t.post_form(&params, &decide).await.text().contains("Sign in to connect"));

    // A form rendered before the login is not valid after it.
    let page = t.authorize_page(&params).await.text();
    let marker = "name=\"form_token\" value=\"";
    let start = page.find(marker).unwrap() + marker.len();
    let anonymous_token = page[start..].split('"').next().unwrap().to_string();
    t.login(&params).await;
    assert_eq!(t.post_raw(&params, &decide, Some(&anonymous_token)).await.status, StatusCode::FORBIDDEN);

    // Forged posts: no token, or the token of a form for other parameters.
    assert_eq!(t.post_raw(&params, &decide, None).await.status, StatusCode::FORBIDDEN);
    assert_eq!(t.post_raw(&params, &decide, Some("nope")).await.status, StatusCode::FORBIDDEN);
    let other_params = t.authorize_params(&client_id, &[("state", "st-2")]);
    let page = t.authorize_page(&other_params).await.text();
    let start = page.find(marker).unwrap() + marker.len();
    let other_token = page[start..].split('"').next().unwrap().to_string();
    assert_eq!(t.post_raw(&params, &decide, Some(&other_token)).await.status, StatusCode::FORBIDDEN);
    // And the token of another browser.
    let saved = std::mem::take(&mut t.browser);
    let page = t.authorize_page(&params).await.text();
    let start = page.find(marker).unwrap() + marker.len();
    let foreign_token = page[start..].split('"').next().unwrap().to_string();
    t.browser = saved;
    assert_eq!(t.post_raw(&params, &decide, Some(&foreign_token)).await.status, StatusCode::FORBIDDEN);

    let codes: i64 = sqlx::query_scalar("SELECT count(*) FROM oauth_codes WHERE user_id = $1")
        .bind(t.user.id)
        .fetch_one(t.h.db())
        .await
        .unwrap();
    assert_eq!(codes, 0);

    // Logging out ends the session.
    assert!(t.post_form(&params, &[("action", "logout")]).await.text().contains("Sign in to connect"));
    assert!(t.post_form(&params, &decide).await.text().contains("Sign in to connect"));
    t.h.cleanup().await;
}

#[tokio::test]
async fn session_ends_when_the_password_changes() {
    let Some(mut t) = Mcp::new().await else { return };
    let client_id = t.client_id().await;
    let params = t.authorize_params(&client_id, &[]);
    assert!(t.login(&params).await.text().contains("Allow access?"));
    assert!(t.authorize_page(&params).await.text().contains("Allow access?"));
    geoagents_server::auth::set_password(t.h.db(), t.user.id, "another-1", crate::common::PASSWORD_ITERATIONS)
        .await
        .unwrap();
    assert!(t.authorize_page(&params).await.text().contains("Sign in to connect"));
    t.h.cleanup().await;
}

#[tokio::test]
async fn bad_client_or_redirect_is_shown_never_redirected() {
    let Some(mut t) = Mcp::new().await else { return };
    let client_id = t.client_id().await;
    for params in [
        t.authorize_params("gac_unknown", &[]),
        t.authorize_params(&client_id, &[("redirect_uri", "https://evil.example.com/cb")]),
    ] {
        let response = t.authorize_page(&params).await;
        assert_eq!(response.status, StatusCode::BAD_REQUEST);
        assert!(response.headers.get("location").is_none());
    }
    // What the client sent is escaped in the page.
    let params = t.authorize_params(&client_id, &[("state", "\"><script>alert(1)</script>")]);
    let page = t.authorize_page(&params).await.text();
    assert!(!page.contains("<script>alert(1)"));
    assert!(page.contains("&lt;script&gt;"));
    t.h.cleanup().await;
}

#[tokio::test]
async fn pkce_is_mandatory_and_checked() {
    let Some(mut t) = Mcp::new().await else { return };
    let client_id = t.client_id().await;
    for change in [("code_challenge", ""), ("code_challenge_method", "plain")] {
        let params = t.authorize_params(&client_id, &[change]);
        let response = t.authorize_page(&params).await;
        assert_eq!(response.status, StatusCode::FOUND);
        assert_eq!(location_query(&response)["error"], "invalid_request");
    }
    let params = t.authorize_params(&client_id, &[("response_type", "token")]);
    assert_eq!(location_query(&t.authorize_page(&params).await)["error"], "unsupported_response_type");

    let code = t.get_code(&client_id).await;
    let wrong = t.exchange(&client_id, &code, &"w".repeat(64)).await;
    assert_eq!(wrong.status, StatusCode::BAD_REQUEST);
    assert_eq!(wrong.json()["error"], "invalid_grant");
    // The code was burnt by the failed attempt.
    assert_eq!(t.exchange(&client_id, &code, &verifier()).await.json()["error"], "invalid_grant");
    t.h.cleanup().await;
}

#[tokio::test]
async fn code_is_single_use_and_bound_to_its_client() {
    let Some(mut t) = Mcp::new().await else { return };
    let client_id = t.client_id().await;
    let code = t.get_code(&client_id).await;
    assert_eq!(t.exchange(&client_id, &code, &verifier()).await.status, StatusCode::OK);
    assert_eq!(t.exchange(&client_id, &code, &verifier()).await.json()["error"], "invalid_grant");

    let other_client = t.client_id().await;
    let code = t.get_code(&client_id).await;
    assert_eq!(t.exchange(&other_client, &code, &verifier()).await.json()["error"], "invalid_grant");

    // Client authentication and grant types.
    let unknown = t.exchange("gac_unknown", "x", &verifier()).await;
    assert_eq!((unknown.status, unknown.json()["error"].clone()), (StatusCode::UNAUTHORIZED, json!("invalid_client")));
    let grant = Call::post("/mcp/oauth/token")
        .form(&[("grant_type", "password"), ("client_id", &client_id)])
        .send(t.app())
        .await;
    assert_eq!(grant.json()["error"], "unsupported_grant_type");

    // A confidential client must present its secret (post or Basic).
    let secret = t.register(json!({"token_endpoint_auth_method": "client_secret_basic"})).await.json();
    let (secret_id, secret_value) = (secret["client_id"].as_str().unwrap(), secret["client_secret"].as_str().unwrap());
    let form = [("grant_type", "refresh_token"), ("refresh_token", "grt_nope")];
    let without = Call::post("/mcp/oauth/token")
        .form(&[form[0], form[1], ("client_id", secret_id)])
        .send(t.app())
        .await;
    assert_eq!(without.status, StatusCode::UNAUTHORIZED);
    let basic = base64::engine::general_purpose::STANDARD.encode(format!("{secret_id}:{secret_value}"));
    let with = Call::post("/mcp/oauth/token")
        .form(&form)
        .header("authorization", &format!("Basic {basic}"))
        .send(t.app())
        .await;
    assert_eq!((with.status, with.json()["error"].clone()), (StatusCode::BAD_REQUEST, json!("invalid_grant")));
    t.h.cleanup().await;
}

#[tokio::test]
async fn refresh_rotates_and_reuse_revokes_the_family() {
    let Some(mut t) = Mcp::new().await else { return };
    let client_id = t.client_id().await;
    let code = t.get_code(&client_id).await;
    let first = t.exchange(&client_id, &code, &verifier()).await.json();
    let (first_access, first_refresh) =
        (first["access_token"].as_str().unwrap(), first["refresh_token"].as_str().unwrap());

    let second = t.refresh(&client_id, first_refresh).await.json();
    let second_access = second["access_token"].as_str().unwrap();
    assert_ne!(second_access, first_access);
    assert_eq!(t.ping(first_access).await, StatusCode::UNAUTHORIZED);
    assert_eq!(t.ping(second_access).await, StatusCode::OK);

    // The old refresh token shows up again: the current token is revoked too.
    assert_eq!(t.refresh(&client_id, first_refresh).await.json()["error"], "invalid_grant");
    assert_eq!(t.ping(second_access).await, StatusCode::UNAUTHORIZED);
    t.h.cleanup().await;
}

#[tokio::test]
async fn expired_revoked_or_foreign_tokens_are_rejected() {
    let Some(mut t) = Mcp::new().await else { return };
    let tokens = t.access_token().await;
    let access = tokens["access_token"].as_str().unwrap();
    assert_eq!(t.ping(access).await, StatusCode::OK);

    // Issued for another resource.
    let elsewhere = t.h.app_with(|s| s.public_base_url = "https://other.example.com".into());
    assert_eq!(t.rpc_on(&elsewhere, "ping", json!({}), Some(access)).await.status, StatusCode::UNAUTHORIZED);

    sqlx::query("UPDATE oauth_tokens SET access_expires_at = now() WHERE user_id = $1")
        .bind(t.user.id)
        .execute(t.h.db())
        .await
        .unwrap();
    assert_eq!(t.ping(access).await, StatusCode::UNAUTHORIZED);

    let tokens = t.access_token().await;
    sqlx::query("UPDATE users SET is_active = FALSE WHERE id = $1").bind(t.user.id).execute(t.h.db()).await.unwrap();
    assert_eq!(t.ping(tokens["access_token"].as_str().unwrap()).await, StatusCode::UNAUTHORIZED);
    // Neither does the API token of a disabled user.
    assert_eq!(t.ping(&t.token).await, StatusCode::UNAUTHORIZED);
    t.h.cleanup().await;
}

#[tokio::test]
async fn disabled_server_does_not_exist() {
    let Some(t) = Mcp::new().await else { return };
    let disabled = t.h.app_with(|s| s.mcp_enabled = false);
    for path in ["/mcp", "/mcp/health", "/.well-known/oauth-authorization-server", "/mcp/oauth/authorize"] {
        assert_eq!(Call::get(path).send(&disabled).await.status, StatusCode::NOT_FOUND, "{path}");
    }
    assert_eq!(Call::get("/mcp/health").send(t.app()).await.json()["status"], "ok");
    t.h.cleanup().await;
}

#[tokio::test]
async fn registration_and_login_are_rate_limited() {
    let Some(mut t) = Mcp::new().await else { return };
    // The limiter belongs to the state, so other tests do not count here.
    let mut last = StatusCode::OK;
    for _ in 0..11 {
        last = t.register(json!({})).await.status;
    }
    assert_eq!(last, StatusCode::TOO_MANY_REQUESTS);

    t.h.state.rate.clear();
    let client_id = t.client_id().await;
    let params = t.authorize_params(&client_id, &[]);
    let username = t.user.username.clone();
    let mut page = String::new();
    for _ in 0..11 {
        page = t.post_form(&params, &[("action", "login"), ("username", &username), ("password", "bad")]).await.text();
    }
    assert!(page.contains("Too many attempts"), "{page}");
    t.h.cleanup().await;
}

// ── Tools ──────────────────────────────────────────────────────────────────

#[tokio::test]
async fn tools_are_listed() {
    let Some(t) = Mcp::new().await else { return };
    let listed = t.rpc("tools/list", json!({}), Some(&t.token)).await;
    assert_eq!(listed.header("access-control-allow-origin"), "*");
    let listed = listed.json();
    let mut names: Vec<&str> =
        listed["result"]["tools"].as_array().unwrap().iter().map(|tool| tool["name"].as_str().unwrap()).collect();
    names.sort();
    assert_eq!(
        names,
        ["ask_agent", "describe_agent", "get_run", "get_run_geojson", "list_agents", "list_gis_tools", "run_gis_tool"]
    );
    t.h.cleanup().await;
}

#[tokio::test]
async fn only_the_users_agents_are_visible() {
    let Some(t) = Mcp::new().await else { return };
    let result = t.tool("list_agents", json!({})).await;
    let data = &result["structuredContent"];
    // Shared agents of the development database may be listed too.
    let mine: Vec<&Value> =
        data["agents"].as_array().unwrap().iter().filter(|a| a["name"].as_str().unwrap().contains(&t.h.tag)).collect();
    assert_eq!(mine.len(), 1);
    assert_eq!(mine[0]["name"], t.agent.name);
    assert_eq!(mine[0]["layers"], json!(["tramos"]));
    assert_eq!(mine[0]["tool_count"], 2);
    // The text is the JSON as Python writes it.
    let text = result["content"][0]["text"].as_str().unwrap();
    assert!(text.starts_with("{\"agents\": [{\"id\": "), "{text}");
    assert_eq!(serde_json::from_str::<Value>(text).unwrap(), *data);

    let described = t.tool("describe_agent", json!({"agent": t.agent.name})).await;
    let described = &described["structuredContent"];
    assert_eq!(described["layers"][0]["field_values"], json!({"tipo": ["a", "b"]}));
    assert_eq!(described["tools"], json!(["utils.now", "utils.ping"]));
    assert!(!described.to_string().contains("gis_db_connections"));
    // By id, as a number or as text.
    let by_id = t.tool("describe_agent", json!({"agent": t.agent.id.to_string()})).await;
    assert_eq!(by_id["structuredContent"]["id"], t.agent.id);

    let denied = t.tool("describe_agent", json!({"agent": t.private.id})).await;
    assert_eq!(denied["isError"], true);
    assert_eq!(
        denied["content"][0]["text"],
        format!("Error: Agent not found or not available to you: {}. Use list_agents.", t.private.id)
    );
    let denied = t.tool("describe_agent", json!({"agent": "no such"})).await;
    assert!(denied["content"][0]["text"].as_str().unwrap().contains("'no such'"));
    t.h.cleanup().await;
}

#[tokio::test]
async fn ask_agent_creates_and_executes_a_run_in_a_session() {
    let Some(t) = Mcp::new().await else { return };
    let bbox = json!({"west": -6.1, "south": 37.3, "east": -6.0, "north": 37.4});
    let first = t
        .tool("ask_agent", json!({"agent": t.agent.name, "question": "¿Cuántos tramos hay?", "bbox": bbox}))
        .await["structuredContent"]
        .clone();
    let second = t
        .tool("ask_agent", json!({"agent": t.agent.name, "question": "¿Y de tipo a?", "session_id": first["session_id"]}))
        .await["structuredContent"]
        .clone();
    assert_eq!(first["answer"], "Hay 3 tramos.");
    assert_eq!(first["status"], "succeeded");
    assert_eq!(first["map"], json!([{"layer": "tramos", "role": "result", "features": 2}]));
    assert_eq!(first["verification"], json!({"verified": 1}));
    let run = t.h.stored_run(first["run_id"].as_i64().unwrap()).await;
    assert_eq!(run.input_json, json!({"goal": "¿Cuántos tramos hay?", "map_context": {"bbox": bbox}}));
    assert_eq!(run.user_id, Some(t.user.id));
    assert_eq!(first["session_id"].as_str().unwrap().len(), 32);
    assert_eq!(second["session_id"], first["session_id"]);

    let detail = t.tool("get_run", json!({"run_id": first["run_id"]})).await["structuredContent"].clone();
    assert_eq!(detail["question"], "¿Cuántos tramos hay?");
    assert_eq!(detail["steps"], json!([{"id": "s1", "tool": "spatial.query_layer", "ok": true}]));

    let missing = t.tool("ask_agent", json!({"agent": t.agent.name, "question": "  "})).await;
    assert_eq!(missing["content"][0]["text"], "Error: question is required");
    let bad_bbox = t.tool("ask_agent", json!({"agent": t.agent.name, "question": "x", "bbox": {"west": "a"}})).await;
    assert_eq!(bad_bbox["isError"], true);

    // The runs of another user do not exist for this one.
    let foreign = t.h.run(t.private.id, t.other.id, json!({"goal": "x"})).await;
    let hidden = t.tool("get_run", json!({"run_id": foreign.id})).await;
    assert_eq!(hidden["isError"], true);
    assert_eq!(hidden["content"][0]["text"], format!("Error: Run not found: {}", foreign.id));
    t.h.cleanup().await;
}

#[tokio::test]
async fn blocked_tools_and_the_catalog_of_the_agent() {
    let Some(t) = Mcp::new().await else { return };
    let blocked = t.tool("run_gis_tool", json!({"agent": t.agent.name, "tool": "spatial.query_layer"})).await;
    assert_eq!(blocked["isError"], true);
    assert!(blocked["content"][0]["text"].as_str().unwrap().contains("not available"));
    assert!(t.engine_idle());

    let catalog = t.tool("list_gis_tools", json!({"agent": t.agent.name})).await["structuredContent"].clone();
    let mut names: Vec<&str> = catalog["tools"].as_array().unwrap().iter().map(|x| x["name"].as_str().unwrap()).collect();
    names.sort();
    assert_eq!(names, ["utils.now", "utils.ping"]);
    let one = t.tool("list_gis_tools", json!({"agent": t.agent.name, "tool": "utils.ping"})).await;
    assert_eq!(one["structuredContent"]["tools"].as_array().unwrap().len(), 1);
    let none = t.tool("list_gis_tools", json!({"agent": t.agent.name, "tool": "spatial.nearby"})).await;
    assert_eq!(none["isError"], true);
    t.h.cleanup().await;
}

impl Mcp {
    fn engine_idle(&self) -> bool {
        self.h.engine.executed.lock().unwrap().is_empty()
    }
}

#[tokio::test]
async fn huge_results_are_cut_and_said_so() {
    let Some(t) = Mcp::new().await else { return };
    let small = t.h.app_with(|s| s.mcp_max_result_chars = 80);
    let result = t.tool_on(&small, "describe_agent", json!({"agent": t.agent.name})).await;
    assert!(result.get("structuredContent").is_none());
    let text = result["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("[Result cut: "), "{text}");
    assert!(text.contains("only the first 80 are shown"));
    assert_eq!(text.find("\n\n[Result cut"), Some(text.char_indices().nth(80).unwrap().0));
    t.h.cleanup().await;
}

#[tokio::test]
async fn protocol_edges() {
    let Some(t) = Mcp::new().await else { return };
    let code = |response: Response| response.json()["error"]["code"].clone();
    assert_eq!(code(t.rpc("tools/call", json!({"name": "nope"}), Some(&t.token)).await), -32602);
    assert_eq!(code(t.rpc("unknown/method", json!({}), Some(&t.token)).await), -32601);
    let call = |body: &str| Call::post("/mcp").raw("application/json", body).bearer(&t.token);

    let notification = call(r#"{"jsonrpc": "2.0", "method": "notifications/initialized"}"#).send(t.app()).await;
    assert_eq!(notification.status, StatusCode::ACCEPTED);
    assert!(notification.body.is_empty());
    assert_eq!(call("{not json").send(t.app()).await.status, StatusCode::BAD_REQUEST);
    assert_eq!(code(call(r#"{"id": 1, "method": "ping"}"#).send(t.app()).await), -32600);

    let batch = call(
        r#"[{"jsonrpc": "2.0", "id": 1, "method": "ping"},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": "b", "method": "resources/list"}]"#,
    )
    .send(t.app())
    .await
    .json();
    assert_eq!(
        batch,
        json!([{"jsonrpc": "2.0", "id": 1, "result": {}}, {"jsonrpc": "2.0", "id": "b", "result": {"resources": []}}])
    );

    let preflight = Call::new(axum::http::Method::OPTIONS, "/mcp").send(t.app()).await;
    assert_eq!(preflight.status, StatusCode::NO_CONTENT);
    assert!(preflight.header("access-control-allow-headers").contains("Authorization"));
    t.h.cleanup().await;
}

// ── Tunnel scope ───────────────────────────────────────────────────────────

const TUNNEL_HOST: &str = "calm-river-12.trycloudflare.com";

#[tokio::test]
async fn a_tunnel_host_only_reaches_the_mcp_server() {
    let Some(h) = Harness::new().await else { return };
    let app = h.app_with(|s| s.allowed_hosts = vec![HOST.into(), ".trycloudflare.com".into()]);
    let get = |path: &'static str| Call::get(path).host(TUNNEL_HOST).header("x-forwarded-proto", "https");
    assert_eq!(get("/mcp/health").send(&app).await.status, StatusCode::OK);
    assert_eq!(get("/.well-known/oauth-protected-resource/mcp").send(&app).await.status, StatusCode::OK);
    for path in ["/", "/api/agents/", "/admin/", "/api/token/", "/static/viewer/viewer.js"] {
        assert_eq!(get(path).send(&app).await.status, StatusCode::NOT_FOUND, "{path}");
    }
    // Through the normal host everything is as usual.
    assert_eq!(Call::get("/api/agents/").send(&app).await.status, StatusCode::UNAUTHORIZED);
    let all = h.app_with(|s| {
        s.allowed_hosts = vec![HOST.into(), ".trycloudflare.com".into()];
        s.mcp_tunnel_expose_all = true;
    });
    assert_eq!(get("/api/agents/").send(&all).await.status, StatusCode::UNAUTHORIZED);
    h.cleanup().await;
}

#[tokio::test]
async fn metadata_through_the_tunnel_uses_its_public_https_url() {
    let Some(h) = Harness::new().await else { return };
    let app = h.app_with(|s| {
        s.allowed_hosts = vec![HOST.into(), ".trycloudflare.com".into()];
        s.behind_proxy = true;
    });
    let call = Call::get("/.well-known/oauth-protected-resource/mcp").host(TUNNEL_HOST);
    let data = call.header("x-forwarded-proto", "https").send(&app).await.json();
    assert_eq!(data["resource"], format!("https://{TUNNEL_HOST}/mcp"));

    // Without a proxy in front, the header is whatever the client wrote.
    let direct = h.app_with(|s| s.allowed_hosts = vec![HOST.into()]);
    let data = Call::get("/.well-known/oauth-protected-resource/mcp")
        .header("x-forwarded-proto", "https")
        .send(&direct)
        .await
        .json();
    assert_eq!(data["resource"], RESOURCE);
    h.cleanup().await;
}
