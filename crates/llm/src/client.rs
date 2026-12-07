//! (stub — contract) LLM client. Port of agents_llm/client.py.

use anyhow::Result;
use geoagents_common::{Ctx, LlmConfig, Settings};
use serde_json::Value;

pub const OPENAI: &str = "openai";
pub const ANTHROPIC: &str = "anthropic";
pub const OPENCODE_GO: &str = "opencode-go";
pub const OPENAI_COMPATIBLE: &str = "openai-compatible";

/// Lowercased provider, or an error naming the valid ones.
pub fn check_provider(_provider: &str) -> Result<String> {
    todo!()
}

/// Provider key in the environment. The generic one counts for the provider of the environment.
pub fn env_api_key(_settings: &Settings, _provider: &str) -> String {
    todo!()
}

/// Default model of a provider ("" if it has none).
pub fn provider_default_model(_provider: &str) -> &'static str {
    todo!()
}

/// `[{id, label, default_model, base_url, needs_base_url, env_key_configured, ...}]` as the Python providers_catalog().
pub fn providers_catalog(_settings: &Settings) -> Vec<Value> {
    todo!()
}

/// Configuration in force: ctx.llm_override, then the stored row (decrypted), then the environment.
pub async fn llm_config(_ctx: &Ctx) -> Result<LlmConfig> {
    todo!()
}

/// Context that uses the current configuration with another model.
pub async fn with_model(_ctx: &Ctx, _model: &str) -> Result<Ctx> {
    todo!()
}

/// Model in force (configured or the provider default); error if none.
pub async fn default_model(_ctx: &Ctx) -> Result<String> {
    todo!()
}

/// Fails if the provider has no key (what building the SDK client does in Python).
pub async fn ensure_configured(_ctx: &Ctx) -> Result<()> {
    todo!()
}

pub async fn list_models(_ctx: &Ctx, _limit: usize) -> Result<Vec<String>> {
    todo!()
}

/// Totals of the calls collected in a usage sink:
/// `{calls, prompt_tokens, completion_tokens, cached_tokens, latency_ms}`.
pub fn summarize_llm_usage(_calls: &[Value]) -> Value {
    todo!()
}

#[derive(Debug, Clone)]
pub struct ChatRequest<'a> {
    pub system_prompt: &'a str,
    pub user_prompt: &'a str,
    /// None = model in force.
    pub model: Option<&'a str>,
    pub temperature: f64,
    /// Seconds. None = AGENTS_OPENAI_TIMEOUT_SECONDS.
    pub timeout: Option<f64>,
    pub json_schema: Option<&'a Value>,
    pub schema_name: &'a str,
    pub strict: bool,
}

impl<'a> ChatRequest<'a> {
    pub fn new(system_prompt: &'a str, user_prompt: &'a str) -> Self {
        ChatRequest {
            system_prompt,
            user_prompt,
            model: None,
            temperature: 0.2,
            timeout: None,
            json_schema: None,
            schema_name: "response",
            strict: false,
        }
    }
}

/// Calls the LLM and returns its JSON answer. Records usage in ctx.usage.
pub async fn chat_completion_json(_ctx: &Ctx, _req: ChatRequest<'_>) -> Result<Value> {
    todo!()
}

pub async fn chat_completion_text(_ctx: &Ctx, _req: ChatRequest<'_>) -> Result<String> {
    todo!()
}
