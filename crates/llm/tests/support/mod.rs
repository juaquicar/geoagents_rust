//! Shared by the integration tests: the Python golden outputs, a registry
//! with stand-ins of the real tools, contexts with and without database, and
//! a tiny local HTTP server that plays the LLM provider.
#![allow(dead_code)] // each test binary uses a part

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use geoagents_common::models::Agent;
use geoagents_common::{db, App, Ctx, JsonMap, LlmConfig, Registry, Settings, Tool, ToolResult};
use once_cell::sync::Lazy;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("{}: {err}", path.display())))
        .unwrap()
}

/// Outputs of the Python version for fixed inputs (see fixtures/make_golden.py).
pub static GOLDEN: Lazy<Value> = Lazy::new(|| fixture("python_golden.json"));

/// `export_tools_catalog()` of the Python version.
pub static TOOLS_CATALOG: Lazy<Vec<Value>> =
    Lazy::new(|| fixture("tools_catalog.json").as_array().unwrap().clone());

pub fn list(value: &Value) -> &[Value] {
    value.as_array().map(Vec::as_slice).unwrap_or(&[])
}

pub fn strings(value: &Value) -> Vec<String> {
    list(value).iter().filter_map(Value::as_str).map(str::to_string).collect()
}

/// A tool with the name and schema of the real one; it is never invoked.
struct FakeTool {
    name: &'static str,
    description: &'static str,
    schema: Value,
}

#[async_trait::async_trait]
impl Tool for FakeTool {
    fn name(&self) -> &'static str {
        self.name
    }
    fn description(&self) -> &'static str {
        self.description
    }
    fn input_schema(&self) -> Value {
        self.schema.clone()
    }
    async fn invoke(&self, _ctx: &Ctx, _args: &JsonMap) -> anyhow::Result<ToolResult> {
        Ok(ToolResult::err("fake tool"))
    }
}

/// Registry with the 25 spatial tools of the Python catalog (plus the utils ones it brings).
pub fn registry() -> Registry {
    let mut registry = Registry::new();
    for tool in TOOLS_CATALOG.iter() {
        let name = tool["name"].as_str().unwrap();
        if registry.contains(name) {
            continue;
        }
        registry.register(FakeTool {
            name: Box::leak(name.to_string().into_boxed_str()),
            description: Box::leak(tool["description"].as_str().unwrap().to_string().into_boxed_str()),
            schema: tool["input_schema"].clone(),
        });
    }
    registry
}

/// Settings of the workspace `.env`, with the LLM part neutralized: every
/// test says which provider it talks to.
pub fn settings() -> Option<Settings> {
    if std::env::var_os("GEOAGENTS_BASE_DIR").is_none() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        std::env::set_var("GEOAGENTS_BASE_DIR", root);
    }
    std::env::set_var("GEOAGENTS_DEBUG", "true");
    let mut settings = Settings::from_env().ok()?;
    settings.llm_provider = "openai".into();
    settings.llm_api_key = String::new();
    settings.llm_base_url = String::new();
    settings.openai_api_key = String::new();
    settings.anthropic_api_key = String::new();
    settings.opencode_api_key = String::new();
    settings.llm_effort = String::new();
    settings.default_llm_model = String::new();
    settings.llm_settings_from_db = false;
    settings.llm_structured_outputs = true;
    settings.llm_timeout_seconds = 10.0;
    settings.llm_max_retries = 0;
    settings.synthesizer_timeout_seconds = 10.0;
    settings.synthesizer_max_items = 25;
    settings.response_language = "auto".into();
    settings.gis_layers = Vec::new();
    Some(settings)
}

/// Context whose database never answers: for what must work without one.
pub fn offline_ctx(settings: Settings) -> Ctx {
    let options = sqlx::postgres::PgConnectOptions::new().host("127.0.0.1").port(1).username("nobody");
    let pool = sqlx::postgres::PgPoolOptions::new()
        .acquire_timeout(Duration::from_millis(250))
        .connect_lazy_with(options);
    Ctx::new(App::new(settings, pool, registry()))
}

/// Context on the test database, or None (the test is skipped) without one.
pub async fn db_ctx(settings: Settings) -> Option<Ctx> {
    let pool = db::connect(&settings.db).await.ok()?;
    db::migrate(&pool).await.ok()?;
    Some(Ctx::new(App::new(settings, pool, registry())))
}

pub fn agent(name: &str, profile: &str, allowlist: &[String], catalog: &Value) -> Agent {
    Agent {
        id: 0,
        name: name.to_string(),
        owner_id: None,
        system_prompt: "Eres un agente GIS.".into(),
        is_active: true,
        profile: profile.to_string(),
        llm_model: String::new(),
        created_at: chrono::Utc::now(),
        tool_allowlist: json!(allowlist),
        gis_db_connections: json!([]),
        gis_layers_catalog: catalog.clone(),
        gis_catalog_updated_at: None,
    }
}

pub fn llm(provider: &str, base_url: &str, model: &str) -> LlmConfig {
    LlmConfig {
        provider: provider.into(),
        api_key: "test-key".into(),
        base_url: base_url.into(),
        model: model.into(),
        effort: String::new(),
        source: "override".into(),
    }
}

// ── Fake provider ──────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct Received {
    pub method: String,
    pub path: String,
    /// Names in lower case.
    pub headers: Vec<(String, String)>,
    pub body: Value,
}

impl Received {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(key, _)| key == name).map(|(_, value)| value.as_str())
    }
}

#[derive(Debug, Clone)]
pub struct Reply {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: String,
}

impl Reply {
    pub fn json(status: u16, body: Value) -> Reply {
        Reply { status, headers: Vec::new(), body: body.to_string() }
    }

    pub fn with_header(mut self, name: &str, value: &str) -> Reply {
        self.headers.push((name.to_string(), value.to_string()));
        self
    }

    /// Chat completion of the OpenAI API whose message is `content`.
    pub fn openai(content: &str) -> Reply {
        Reply::json(
            200,
            json!({
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30, "prompt_tokens_details": {"cached_tokens": 100}},
            }),
        )
    }

    /// Answer of the Anthropic Messages API whose text is `text`.
    pub fn anthropic(text: &str, stop_reason: &str) -> Reply {
        Reply::json(
            200,
            json!({
                "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": text}],
                "stop_reason": stop_reason,
                "usage": {"input_tokens": 20, "output_tokens": 7, "cache_read_input_tokens": 900,
                          "cache_creation_input_tokens": 80},
            }),
        )
    }

    /// Error body of the OpenAI API.
    pub fn error(status: u16, message: &str) -> Reply {
        Reply::json(status, json!({"error": {"message": message}}))
    }
}

type Responder = dyn Fn(&Received) -> Reply + Send + Sync;

/// Local HTTP server that records what it receives. It answers the queued
/// replies in order and, once they run out, what `fallback` says. It stops
/// when dropped.
pub struct FakeLlm {
    pub url: String,
    received: Arc<Mutex<Vec<Received>>>,
    queue: Arc<Mutex<VecDeque<Reply>>>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for FakeLlm {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl FakeLlm {
    pub async fn start() -> FakeLlm {
        FakeLlm::with(|_| Reply::error(500, "no reply queued")).await
    }

    pub async fn with(fallback: impl Fn(&Received) -> Reply + Send + Sync + 'static) -> FakeLlm {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let received: Arc<Mutex<Vec<Received>>> = Default::default();
        let queue: Arc<Mutex<VecDeque<Reply>>> = Default::default();
        let fallback: Arc<Responder> = Arc::new(fallback);
        let (seen, pending) = (received.clone(), queue.clone());
        let task = tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else { return };
                let (seen, pending, fallback) = (seen.clone(), pending.clone(), fallback.clone());
                tokio::spawn(async move {
                    let Some(request) = read_request(&mut socket).await else { return };
                    let queued = pending.lock().unwrap().pop_front();
                    let reply = queued.unwrap_or_else(|| fallback(&request));
                    seen.lock().unwrap().push(request);
                    let mut head = format!(
                        "HTTP/1.1 {} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n",
                        reply.status,
                        reply.body.len()
                    );
                    for (name, value) in &reply.headers {
                        head.push_str(&format!("{name}: {value}\r\n"));
                    }
                    head.push_str("\r\n");
                    let _ = socket.write_all(head.as_bytes()).await;
                    let _ = socket.write_all(reply.body.as_bytes()).await;
                    let _ = socket.shutdown().await;
                });
            }
        });
        FakeLlm { url, received, queue, task }
    }

    pub fn push(&self, reply: Reply) -> &FakeLlm {
        self.queue.lock().unwrap().push_back(reply);
        self
    }

    pub fn received(&self) -> Vec<Received> {
        self.received.lock().unwrap().clone()
    }

    /// Bodies of the requests received, in order.
    pub fn bodies(&self) -> Vec<Value> {
        self.received().into_iter().map(|request| request.body).collect()
    }
}

async fn read_request(socket: &mut tokio::net::TcpStream) -> Option<Received> {
    let mut data: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 8192];
    let head_end = loop {
        if let Some(position) = data.windows(4).position(|window| window == b"\r\n\r\n") {
            break position;
        }
        let read = socket.read(&mut chunk).await.ok()?;
        if read == 0 {
            return None;
        }
        data.extend_from_slice(&chunk[..read]);
    };
    let head = String::from_utf8_lossy(&data[..head_end]).to_string();
    let mut lines = head.split("\r\n");
    let mut request_line = lines.next()?.split(' ');
    let (method, path) = (request_line.next()?.to_string(), request_line.next()?.to_string());
    let headers: Vec<(String, String)> = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(name, value)| (name.trim().to_lowercase(), value.trim().to_string()))
        .collect();
    let length: usize =
        headers.iter().find(|(name, _)| name == "content-length").and_then(|(_, v)| v.parse().ok()).unwrap_or(0);
    let mut body = data[head_end + 4..].to_vec();
    while body.len() < length {
        let read = socket.read(&mut chunk).await.ok()?;
        if read == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..read]);
    }
    let body = serde_json::from_slice(&body).unwrap_or(Value::Null);
    Some(Received { method, path, headers, body })
}

// ── Private schema ─────────────────────────────────────────────────────────

/// Context on the test database whose connections look first at a schema of
/// the test, with copies of the tables it names. The shared tables are never
/// written. Call `drop_schema` at the end.
pub struct TestSchema {
    pub ctx: Ctx,
    pub name: String,
}

impl TestSchema {
    /// None (the test is skipped) without a database.
    pub async fn create(settings: Settings, tables: &[&str]) -> Option<TestSchema> {
        let admin = db::connect(&settings.db).await.ok()?;
        db::migrate(&admin).await.ok()?;
        let name = format!("llm_test_{}", uuid::Uuid::new_v4().simple());
        sqlx::query(&format!("CREATE SCHEMA {name}")).execute(&admin).await.ok()?;
        for table in tables {
            let copy = format!("CREATE TABLE {name}.{table} (LIKE public.{table} INCLUDING DEFAULTS)");
            sqlx::query(&copy).execute(&admin).await.unwrap();
        }
        admin.close().await;

        let options = db::connect_options(&settings.db).options([("search_path", format!("{name},public"))]);
        let pool = sqlx::postgres::PgPoolOptions::new().max_connections(4).connect_with(options).await.ok()?;
        Some(TestSchema { ctx: Ctx::new(App::new(settings, pool, registry())), name })
    }

    pub async fn drop_schema(self) {
        let drop = format!("DROP SCHEMA {} CASCADE", self.name);
        sqlx::query(&drop).execute(self.ctx.db()).await.unwrap();
    }
}
