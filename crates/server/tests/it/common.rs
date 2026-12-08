//! Shared harness of the integration tests: the router driven in-process
//! against the development database, with the slow parts (LLM, remote GIS)
//! replaced by a fake engine.
//!
//! Every row created in the shared tables carries a random tag in its name
//! and is deleted by [`Harness::cleanup`].

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use async_trait::async_trait;
use axum::body::Body;
use axum::http::{HeaderMap, Method, Request, StatusCode};
use axum::Router;
use geoagents_common::models::{Agent, Run, User};
use geoagents_common::{db, App, Ctx, Settings};
use geoagents_core::background::Launch;
use geoagents_server::{auth, router, tool_registry, AppState, Engine};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use sqlx::PgPool;
use tower::ServiceExt;

pub const HOST: &str = "localhost";
pub const PASSWORD_ITERATIONS: u32 = 1000;

/// What the fake engine answers to a background launch.
#[derive(Clone, Copy, PartialEq)]
pub enum Background {
    Start,
    Busy,
    AlreadyRunning,
    Queue,
}

/// Engine without LLM: a question gets a canned answer; a direct tool call
/// is executed for real when `real_tools` is set.
pub struct FakeEngine {
    pub background: Mutex<Background>,
    pub executed: Mutex<Vec<i64>>,
    pub inspected: Mutex<Vec<i64>>,
    pub real_tools: bool,
}

impl FakeEngine {
    pub fn new(real_tools: bool) -> FakeEngine {
        FakeEngine {
            background: Mutex::new(Background::Start),
            executed: Mutex::new(Vec::new()),
            inspected: Mutex::new(Vec::new()),
            real_tools,
        }
    }
}

pub fn canned_output() -> Value {
    json!({
        "ok": true,
        "map_selection": {"layers": [{"layer": "tramos", "role": "result", "ids": ["1", "2"]}]},
        "verification_summary": {"counts": {"verified": 1, "refuted": 0}},
        "executed_outputs": [{"id": "s1", "type": "tool", "name": "spatial.query_layer", "ok": true}],
    })
}

async fn finish_canned(pool: &PgPool, run_id: i64) -> Result<Run> {
    geoagents_common::steps::log_step(pool, run_id, "tool", "spatial.query_layer", json!({}), json!({"ok": true}), 3, "")
        .await?;
    let run = sqlx::query_as(
        "UPDATE runs SET status = 'succeeded', final_text = 'Hay 3 tramos.', output_json = $1, \
         started_at = COALESCE(started_at, now()), ended_at = now() WHERE id = $2 RETURNING *",
    )
    .bind(canned_output())
    .bind(run_id)
    .fetch_one(pool)
    .await?;
    Ok(run)
}

#[async_trait]
impl Engine for FakeEngine {
    async fn execute_run(&self, ctx: &Ctx, run_id: i64) -> Result<Run> {
        self.executed.lock().unwrap().push(run_id);
        let run = Run::get(ctx.db(), run_id).await?.expect("run exists");
        if run.input_json.get("fail").is_some() {
            anyhow::bail!("boom");
        }
        if self.real_tools && run.input_json.get("tool_call").is_some() {
            return geoagents_core::runner::execute_run(ctx, run_id).await;
        }
        finish_canned(ctx.db(), run_id).await
    }

    async fn start_background_run(&self, app: &Arc<App>, run_id: i64) -> Result<Launch> {
        let mode = *self.background.lock().unwrap();
        match mode {
            Background::Busy => Ok(Launch::Busy),
            Background::AlreadyRunning => Ok(Launch::AlreadyRunning),
            Background::Queue => {
                sqlx::query("UPDATE runs SET enqueued_at = now() WHERE id = $1").bind(run_id).execute(&app.db).await?;
                Ok(Launch::Queued)
            }
            Background::Start => {
                if !geoagents_core::background::claim_run(app, run_id).await? {
                    return Ok(Launch::AlreadyRunning);
                }
                self.executed.lock().unwrap().push(run_id);
                Ok(Launch::Started)
            }
        }
    }

    async fn inspect_agent_gis(&self, _settings: &Settings, agent: &Agent) -> Result<Vec<Value>> {
        self.inspected.lock().unwrap().push(agent.id);
        let failing = agent
            .connections()
            .iter()
            .any(|conn| conn.get("host").and_then(Value::as_str).is_some_and(|host| host.contains("unreachable")));
        if failing {
            anyhow::bail!("could not connect to the GIS database");
        }
        Ok(vec![json!({"name": "inspected", "table": "inspected", "geometry_kind": "point", "_db_alias": "main"})])
    }
}

pub struct Response {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: Vec<u8>,
}

impl Response {
    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|err| panic!("not JSON ({err}): {} {}", self.status, self.text()))
    }

    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    pub fn header(&self, name: &str) -> &str {
        self.headers.get(name).and_then(|value| value.to_str().ok()).unwrap_or("")
    }
}

/// A request under construction.
pub struct Call {
    method: Method,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Call {
    pub fn new(method: Method, path: &str) -> Call {
        Call { method, path: path.to_string(), headers: vec![("host".into(), HOST.into())], body: Vec::new() }
    }

    pub fn get(path: &str) -> Call {
        Call::new(Method::GET, path)
    }

    pub fn post(path: &str) -> Call {
        Call::new(Method::POST, path)
    }

    pub fn header(mut self, name: &str, value: &str) -> Call {
        self.headers.retain(|(key, _)| key != name);
        self.headers.push((name.to_string(), value.to_string()));
        self
    }

    pub fn host(self, host: &str) -> Call {
        self.header("host", host)
    }

    /// `Authorization: Token <key>`
    pub fn token(self, key: &str) -> Call {
        self.header("authorization", &format!("Token {key}"))
    }

    pub fn bearer(self, key: &str) -> Call {
        self.header("authorization", &format!("Bearer {key}"))
    }

    pub fn json(mut self, body: Value) -> Call {
        self.body = body.to_string().into_bytes();
        self.header("content-type", "application/json")
    }

    pub fn raw(mut self, content_type: &str, body: &str) -> Call {
        self.body = body.as_bytes().to_vec();
        self.header("content-type", content_type)
    }

    pub fn form(self, fields: &[(&str, &str)]) -> Call {
        let mut body = form_urlencoded_pairs(fields);
        if body.is_empty() {
            body.push(' ');
        }
        self.raw("application/x-www-form-urlencoded", body.trim())
    }

    pub async fn send(self, app: &Router) -> Response {
        let mut request = Request::builder().method(self.method).uri(&self.path);
        for (name, value) in &self.headers {
            request = request.header(name, value);
        }
        let response = app.clone().oneshot(request.body(Body::from(self.body)).unwrap()).await.unwrap();
        let (parts, body) = response.into_parts();
        let body = body.collect().await.unwrap().to_bytes().to_vec();
        Response { status: parts.status, headers: parts.headers, body }
    }
}

pub fn form_urlencoded_pairs(fields: &[(&str, &str)]) -> String {
    let mut out = url::form_urlencoded::Serializer::new(String::new());
    for (name, value) in fields {
        out.append_pair(name, value);
    }
    out.finish()
}

/// A browser: keeps the cookies the server sets.
#[derive(Default)]
pub struct Browser {
    pub cookies: BTreeMap<String, String>,
}

impl Browser {
    pub async fn send(&mut self, app: &Router, call: Call) -> Response {
        let header: Vec<String> = self.cookies.iter().map(|(name, value)| format!("{name}={value}")).collect();
        let call = if header.is_empty() { call } else { call.header("cookie", &header.join("; ")) };
        let response = call.send(app).await;
        for value in response.headers.get_all("set-cookie") {
            let pair = value.to_str().unwrap().split(';').next().unwrap();
            let (name, value) = pair.split_once('=').unwrap();
            if value.is_empty() {
                self.cookies.remove(name);
            } else {
                self.cookies.insert(name.to_string(), value.to_string());
            }
        }
        response
    }
}

pub struct Harness {
    pub state: AppState,
    pub app: Router,
    pub engine: Arc<FakeEngine>,
    /// Random text in the name of every row this harness creates.
    pub tag: String,
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("workspace root")
}

/// Settings of the tests: the ones of the workspace `.env`, with what the
/// tests rely on made explicit.
pub fn test_settings() -> Option<Settings> {
    if std::env::var_os("GEOAGENTS_BASE_DIR").is_none() {
        std::env::set_var("GEOAGENTS_BASE_DIR", workspace_root());
    }
    let mut settings = Settings::from_env().ok()?;
    settings.debug = true;
    settings.allowed_hosts = vec![HOST.to_string(), "127.0.0.1".to_string()];
    settings.behind_proxy = false;
    settings.public_base_url = String::new();
    settings.mcp_enabled = true;
    settings.mcp_tunnel = false;
    settings.mcp_tunnel_expose_all = false;
    settings.run_executor = "thread".to_string();
    settings.gis_mvt_min_zoom = 12;
    Some(settings)
}

impl Harness {
    /// None (and a note on stderr) when there is no database to test against.
    pub async fn new() -> Option<Harness> {
        Harness::with(false, |_| {}).await
    }

    pub async fn with(real_tools: bool, adjust: impl FnOnce(&mut Settings)) -> Option<Harness> {
        let Some(mut settings) = test_settings() else {
            eprintln!("skipped: no settings");
            return None;
        };
        adjust(&mut settings);
        let pool = match db::connect(&settings.db).await {
            Ok(pool) => pool,
            Err(err) => {
                eprintln!("skipped: no database ({err})");
                return None;
            }
        };
        if let Err(err) = db::migrate(&pool).await {
            eprintln!("skipped: migrations failed ({err})");
            return None;
        }
        let engine = Arc::new(FakeEngine::new(real_tools));
        let mut state = AppState::new(App::new(settings, pool, tool_registry())).with_engine(engine.clone());
        state.password_iterations = PASSWORD_ITERATIONS;
        let tag = format!("t{}", &uuid::Uuid::new_v4().simple().to_string()[..10]);
        Some(Harness { app: router(state.clone()), state, engine, tag })
    }

    pub fn db(&self) -> &PgPool {
        self.state.db()
    }

    /// The same application with other settings (Django's override_settings).
    pub fn app_with(&self, adjust: impl FnOnce(&mut Settings)) -> Router {
        let mut settings = self.state.settings().clone();
        adjust(&mut settings);
        router(self.state.with_settings(settings))
    }

    /// Unique name for a row.
    pub fn name(&self, base: &str) -> String {
        format!("{base}-{}", self.tag)
    }

    /// Creates a user with password `pw-<base>-1` and returns it with its API token.
    pub async fn user(&self, base: &str, staff: bool) -> (User, String) {
        let username = self.name(base);
        let password = format!("pw-{base}-1");
        let user = auth::create_user(
            self.db(),
            auth::NewUser { username: &username, password: Some(&password), email: "", is_staff: staff, is_superuser: false },
            PASSWORD_ITERATIONS,
        )
        .await
        .unwrap();
        let token = auth::get_or_create_token(self.db(), user.id).await.unwrap();
        (user, token)
    }

    /// Inserts an agent; `fields` may carry tool_allowlist, gis_db_connections,
    /// gis_layers_catalog, system_prompt and is_active.
    pub async fn agent(&self, base: &str, owner: Option<i64>, fields: Value) -> Agent {
        let field = |key: &str, default: Value| fields.get(key).cloned().unwrap_or(default);
        sqlx::query_as(
            "INSERT INTO agents (name, owner_id, tool_allowlist, gis_db_connections, gis_layers_catalog, \
             system_prompt, is_active) VALUES ($1, $2, $3, $4, $5, $6, $7) RETURNING *",
        )
        .bind(self.name(base))
        .bind(owner)
        .bind(field("tool_allowlist", json!([])))
        .bind(field("gis_db_connections", json!([])))
        .bind(field("gis_layers_catalog", json!([])))
        .bind(field("system_prompt", json!("")).as_str().unwrap_or("").to_string())
        .bind(field("is_active", json!(true)).as_bool().unwrap_or(true))
        .fetch_one(self.db())
        .await
        .unwrap()
    }

    pub async fn run(&self, agent_id: i64, user_id: i64, input: Value) -> Run {
        sqlx::query_as("INSERT INTO runs (agent_id, user_id, input_json) VALUES ($1, $2, $3) RETURNING *")
            .bind(agent_id)
            .bind(user_id)
            .bind(input)
            .fetch_one(self.db())
            .await
            .unwrap()
    }

    pub async fn stored_agent(&self, id: i64) -> Agent {
        Agent::get(self.db(), id).await.unwrap().expect("agent exists")
    }

    pub async fn stored_run(&self, id: i64) -> Run {
        Run::get(self.db(), id).await.unwrap().expect("run exists")
    }

    /// Deletes everything this harness created.
    pub async fn cleanup(&self) {
        let like = format!("%-{}", self.tag);
        let like_any = format!("%{}%", self.tag);
        let statements = [
            "DELETE FROM runs WHERE user_id IN (SELECT id FROM users WHERE username LIKE $1) \
             OR agent_id IN (SELECT id FROM agents WHERE name LIKE $1)",
            "DELETE FROM agents WHERE name LIKE $1",
            "DELETE FROM oauth_clients WHERE client_name LIKE $1",
            "DELETE FROM users WHERE username LIKE $1",
        ];
        for sql in statements {
            let pattern = if sql.contains("oauth_clients") { &like_any } else { &like };
            if let Err(err) = sqlx::query(sql).bind(pattern).execute(self.db()).await {
                eprintln!("cleanup failed: {err}");
            }
        }
    }
}
