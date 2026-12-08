//! Shared fixtures of the integration tests.
//!
//! Every test works on its own PostgreSQL schema, with copies of the tables
//! the runner writes to and a connection pool whose `search_path` puts that
//! schema first: nothing is written to the shared tables, and the schema is
//! dropped at the end. Without a database the tests are skipped.

#![allow(dead_code)]

use std::collections::VecDeque;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures::future::BoxFuture;
use futures::FutureExt;
use geoagents_common::models::{Agent, Run, RunStep};
use geoagents_common::{db, App, Ctx, JsonMap, Registry, Settings, Tool, ToolResult};
use geoagents_core::runner::RunLlm;
use geoagents_llm::synthesizer::SynthesisInput;
use serde_json::{json, Value};
use sqlx::postgres::PgPoolOptions;
use sqlx::PgPool;

const TABLES: [&str; 8] =
    ["users", "agents", "runs", "run_steps", "run_memories", "episodes", "episode_patterns", "llm_settings"];

static NEXT_SCHEMA: AtomicU32 = AtomicU32::new(0);

// ── Fake tools ─────────────────────────────────────────────────────────────

type Handler = Arc<dyn Fn(JsonMap) -> BoxFuture<'static, ToolResult> + Send + Sync>;

/// A tool whose behaviour is a closure over its arguments.
pub struct FakeTool {
    name: &'static str,
    handler: Handler,
}

#[async_trait]
impl Tool for FakeTool {
    fn name(&self) -> &'static str {
        self.name
    }
    fn description(&self) -> &'static str {
        "Fake tool."
    }
    fn input_schema(&self) -> Value {
        json!({"type": "object", "properties": {}, "required": []})
    }
    async fn invoke(&self, _ctx: &Ctx, args: &JsonMap) -> anyhow::Result<ToolResult> {
        Ok((self.handler)(args.clone()).await)
    }
}

pub fn tool<F, Fut>(name: &'static str, handler: F) -> FakeTool
where
    F: Fn(JsonMap) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = ToolResult> + Send + 'static,
{
    FakeTool { name, handler: Arc::new(move |args| handler(args).boxed()) }
}

/// A tool that always returns the same data.
pub fn fixed_tool(name: &'static str, data: Value) -> FakeTool {
    tool(name, move |_| {
        let data = data.clone();
        async move { ToolResult::ok(data) }
    })
}

/// Shared list where the fake tools note their calls.
pub type Calls = Arc<Mutex<Vec<String>>>;

pub fn calls() -> Calls {
    Arc::new(Mutex::new(Vec::new()))
}

pub fn seen(calls: &Calls) -> Vec<String> {
    calls.lock().unwrap().clone()
}

// ── Fake LLM ───────────────────────────────────────────────────────────────

/// Planner and synthesizer without network: the plans are handed out in
/// order (the last one repeats) and the synthesis is a fixed text.
#[derive(Default)]
pub struct FakeLlm {
    pub plans: Mutex<VecDeque<Value>>,
    pub final_text: String,
    /// `execution_context` of every call to the planner.
    pub plan_calls: Mutex<Vec<Option<Value>>>,
    /// `{goal, agent_name, agent_profile, language, step_outputs, session_context}` of every synthesis.
    pub synth_calls: Mutex<Vec<Value>>,
    /// Models asked for with `with_model`.
    pub models: Mutex<Vec<String>>,
    /// The planner waits here before answering.
    pub gate: Option<Arc<tokio::sync::Semaphore>>,
    /// Usage entries each call records in the sink, as the real client does.
    pub plan_usage: Option<Value>,
    pub synth_usage: Option<Value>,
    pub plan_error: Option<String>,
    pub with_model_error: Option<String>,
}

impl FakeLlm {
    pub fn new(plans: Vec<Value>, final_text: &str) -> FakeLlm {
        FakeLlm { plans: Mutex::new(plans.into()), final_text: final_text.to_string(), ..Default::default() }
    }

    pub fn plan_count(&self) -> usize {
        self.plan_calls.lock().unwrap().len()
    }
}

fn record_usage(ctx: &Ctx, usage: &Option<Value>) {
    if let (Some(sink), Some(usage)) = (&ctx.usage, usage) {
        sink.lock().unwrap().push(usage.clone());
    }
}

#[async_trait]
impl RunLlm for FakeLlm {
    async fn with_model(&self, ctx: &Ctx, model: &str) -> anyhow::Result<Ctx> {
        if let Some(error) = &self.with_model_error {
            anyhow::bail!("{error}");
        }
        self.models.lock().unwrap().push(model.to_string());
        Ok(ctx.clone())
    }

    async fn plan_run(
        &self,
        ctx: &Ctx,
        _run: &Run,
        _agent: &Agent,
        _payload: &Value,
        execution_context: Option<&Value>,
    ) -> anyhow::Result<Value> {
        self.plan_calls.lock().unwrap().push(execution_context.cloned());
        if let Some(gate) = &self.gate {
            let _permit = gate.acquire().await?;
        }
        if let Some(error) = &self.plan_error {
            anyhow::bail!("{error}");
        }
        record_usage(ctx, &self.plan_usage);
        let mut plans = self.plans.lock().unwrap();
        let plan = if plans.len() > 1 { plans.pop_front() } else { plans.front().cloned() };
        plan.ok_or_else(|| anyhow::anyhow!("no plan left"))
    }

    async fn build_session_context(&self, _ctx: &Ctx, _run: &Run) -> Option<Vec<Value>> {
        None
    }

    async fn synthesize_run(&self, ctx: &Ctx, input: SynthesisInput<'_>) -> anyhow::Result<Value> {
        record_usage(ctx, &self.synth_usage);
        self.synth_calls.lock().unwrap().push(json!({
            "goal": input.goal,
            "agent_name": input.agent_name,
            "agent_profile": input.agent_profile,
            "language": input.language,
            "step_outputs": input.step_outputs,
            "session_context": input.session_context,
        }));
        Ok(json!({"final_text": self.final_text}))
    }
}

// ── Environment ────────────────────────────────────────────────────────────

#[derive(Clone)]
pub struct Env {
    pub app: Arc<App>,
    pub ctx: Ctx,
    /// Schema of this test: its tables and the GIS layers of the test.
    pub schema: String,
}

fn load_settings() -> Option<Settings> {
    if std::env::var_os("GEOAGENTS_BASE_DIR").is_none() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        std::env::set_var("GEOAGENTS_BASE_DIR", root);
    }
    std::env::set_var("GEOAGENTS_DEBUG", "true");
    Settings::from_env().ok()
}

async fn create_env(configure: impl FnOnce(&mut Settings), tools: Vec<FakeTool>) -> Option<Env> {
    let mut settings = load_settings()?;
    let admin = db::connect(&settings.db).await.ok()?;
    db::migrate(&admin).await.ok()?;

    let schema =
        format!("t_core_{}_{}", std::process::id(), NEXT_SCHEMA.fetch_add(1, Ordering::Relaxed));
    sqlx::query(&format!("CREATE SCHEMA {schema}")).execute(&admin).await.ok()?;
    for table in TABLES {
        sqlx::query(&format!("CREATE TABLE {schema}.{table} (LIKE public.{table} INCLUDING ALL)"))
            .execute(&admin)
            .await
            .expect("copy of the table");
    }
    admin.close().await;

    let options =
        db::connect_options(&settings.db).options([("search_path", format!("{schema},public"))]);
    let pool = PgPoolOptions::new().max_connections(10).connect_with(options).await.ok()?;

    configure(&mut settings);
    let mut registry = Registry::new();
    for tool in tools {
        registry.register(tool);
    }
    let app = App::new(settings, pool, registry);
    Some(Env { ctx: Ctx::new(app.clone()), app, schema })
}

/// Runs a test body against its own environment and drops it afterwards,
/// also when the body panics.
pub async fn with_env<C, F, Fut>(configure: C, tools: Vec<FakeTool>, body: F)
where
    C: FnOnce(&mut Settings),
    F: FnOnce(Env) -> Fut,
    Fut: Future<Output = ()>,
{
    let Some(env) = create_env(configure, tools).await else {
        eprintln!("skipped: no database");
        return;
    };
    let outcome = AssertUnwindSafe(body(env.clone())).catch_unwind().await;
    let dropped = sqlx::query(&format!("DROP SCHEMA {} CASCADE", env.schema)).execute(env.db()).await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    dropped.expect("drop of the test schema");
}

impl Env {
    pub fn db(&self) -> &PgPool {
        &self.app.db
    }

    /// An active agent with the given allowlist; `extra` overrides columns
    /// (`llm_model`, `profile`, `gis_layers_catalog`).
    pub async fn agent(&self, allowlist: &[&str], extra: Value) -> Agent {
        let name = format!("agent-{}", NEXT_SCHEMA.fetch_add(1, Ordering::Relaxed));
        sqlx::query_as(
            "INSERT INTO agents (name, is_active, tool_allowlist, llm_model, profile, gis_layers_catalog) \
             VALUES ($1, TRUE, $2, $3, $4, $5) RETURNING *",
        )
        .bind(name)
        .bind(json!(allowlist))
        .bind(extra.get("llm_model").and_then(Value::as_str).unwrap_or(""))
        .bind(extra.get("profile").and_then(Value::as_str).unwrap_or("compact"))
        .bind(extra.get("gis_layers_catalog").cloned().unwrap_or_else(|| json!([])))
        .fetch_one(self.db())
        .await
        .expect("agent")
    }

    pub async fn run(&self, agent: &Agent, input: Value) -> Run {
        sqlx::query_as("INSERT INTO runs (agent_id, input_json) VALUES ($1, $2) RETURNING *")
            .bind(agent.id)
            .bind(input)
            .fetch_one(self.db())
            .await
            .expect("run")
    }

    /// A run with a goal for an agent that may use the given tools.
    pub async fn goal_run(&self, allowlist: &[&str], goal: &str) -> Run {
        let agent = self.agent(allowlist, json!({})).await;
        self.run(&agent, json!({"goal": goal})).await
    }

    pub async fn reload(&self, run: &Run) -> Run {
        Run::get(self.db(), run.id).await.expect("query").expect("run")
    }

    pub async fn steps(&self, run: &Run) -> Vec<RunStep> {
        RunStep::for_run(self.db(), run.id).await.expect("steps")
    }

    /// `kind:name` of the steps of the run, in order.
    pub async fn step_names(&self, run: &Run) -> Vec<String> {
        self.steps(run).await.iter().map(|step| format!("{}:{}", step.kind, step.name)).collect()
    }
}

/// A tool step of a plan over `spatial.query_layer`; `extra` adds or overrides keys.
pub fn tool_step(step_id: &str, layer: &str, extra: Value) -> Value {
    let mut step = json!({
        "id": step_id,
        "type": "tool",
        "name": "spatial.query_layer",
        "args": {"layer": layer},
        "required": true,
    });
    if let Value::Object(extra) = extra {
        for (key, value) in extra {
            step[key] = value;
        }
    }
    step
}

pub fn plan(mut steps: Vec<Value>) -> Value {
    steps.push(json!({"type": "final"}));
    json!({"steps": steps})
}

/// `args["layer"]` of a call.
pub fn layer_of(args: &JsonMap) -> String {
    args.get("layer").and_then(Value::as_str).unwrap_or("").to_string()
}
