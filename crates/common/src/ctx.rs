//! Application state and per-execution context.
//!
//! The Python GeoAgents keeps the active agent, the step deadline, the LLM
//! configuration override and the LLM usage sink in context variables. Here
//! they travel explicitly in a cheap-to-clone [`Ctx`].

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::Value;
use sqlx::PgPool;

use crate::config::Settings;
use crate::gis::GisPools;
use crate::models::Agent;
use crate::tools::Registry;

/// LLM configuration in force. `source`: environment | database | override.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmConfig {
    pub provider: String,
    pub api_key: String,
    pub base_url: String,
    pub model: String,
    pub effort: String,
    pub source: String,
}

/// Calls made to the LLM: each one appends
/// `{model, prompt_tokens, completion_tokens, cached_tokens, latency_ms}`.
pub type UsageSink = Arc<Mutex<Vec<Value>>>;

/// Process-wide state.
pub struct App {
    pub settings: Settings,
    /// GeoAgents own database.
    pub db: PgPool,
    pub registry: Registry,
    pub gis_pools: GisPools,
}

impl App {
    pub fn new(settings: Settings, db: PgPool, registry: Registry) -> Arc<App> {
        Arc::new(App { settings, db, registry, gis_pools: GisPools::default() })
    }
}

#[derive(Clone)]
pub struct Ctx {
    pub app: Arc<App>,
    /// Active agent: its GIS connections and layer catalog are the ones used.
    pub agent: Option<Arc<Agent>>,
    /// LLM configuration for this execution (connection test, evals, the
    /// model of the agent). None = stored settings, then environment.
    pub llm_override: Option<LlmConfig>,
    /// Where LLM calls record their usage, if someone is collecting it.
    pub usage: Option<UsageSink>,
    /// Deadline of the step in course: GIS queries are bounded by it.
    pub deadline: Option<Instant>,
}

impl Ctx {
    pub fn new(app: Arc<App>) -> Ctx {
        Ctx { app, agent: None, llm_override: None, usage: None, deadline: None }
    }

    pub fn settings(&self) -> &Settings {
        &self.app.settings
    }

    pub fn db(&self) -> &PgPool {
        &self.app.db
    }

    pub fn with_agent(&self, agent: Arc<Agent>) -> Ctx {
        Ctx { agent: Some(agent), ..self.clone() }
    }

    pub fn without_agent(&self) -> Ctx {
        Ctx { agent: None, ..self.clone() }
    }

    pub fn with_llm_override(&self, config: LlmConfig) -> Ctx {
        Ctx { llm_override: Some(LlmConfig { source: "override".into(), ..config }), ..self.clone() }
    }

    /// Context that collects LLM usage, and the sink where it lands.
    pub fn collecting_usage(&self) -> (Ctx, UsageSink) {
        let sink: UsageSink = Arc::new(Mutex::new(Vec::new()));
        (Ctx { usage: Some(sink.clone()), ..self.clone() }, sink)
    }

    /// Context whose GIS queries are cancelled after `timeout_s` (0 = no deadline).
    pub fn with_step_timeout(&self, timeout_s: f64) -> Ctx {
        if !(timeout_s > 0.0) || !timeout_s.is_finite() {
            return self.clone();
        }
        Ctx { deadline: Some(Instant::now() + Duration::from_secs_f64(timeout_s)), ..self.clone() }
    }
}
