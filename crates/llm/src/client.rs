//! LLM client. Port of agents_llm/client.py.
//!
//! OpenAI, OpenCode Go and any compatible service speak the chat completions
//! API (the base URL and the key change). Anthropic uses its Messages API.
//! Both are called over HTTP directly, with the request parameters, retries
//! and timeouts the Python SDKs apply.
//!
//! The configuration comes, in this order, from: the one set for the
//! execution in course (`ctx.llm_override`: the connection test, the evals,
//! the model of an agent), the one saved from the viewer (`llm_settings`) and
//! the environment variables.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use geoagents_common::models::LlmSettingsRow;
use geoagents_common::util::truthy;
use geoagents_common::{secrets, Ctx, LlmConfig, Settings};
use once_cell::sync::Lazy;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde_json::{json, Value};

pub const OPENAI: &str = "openai";
pub const ANTHROPIC: &str = "anthropic";
pub const OPENCODE_GO: &str = "opencode-go";
pub const OPENAI_COMPATIBLE: &str = "openai-compatible";

struct ProviderSpec {
    id: &'static str,
    label: &'static str,
    key_setting: &'static str,
    /// Fixed endpoint of the provider ("" = the default of its API).
    base_url: &'static str,
    default_model: &'static str,
}

const PROVIDERS: [ProviderSpec; 4] = [
    ProviderSpec {
        id: OPENAI,
        label: "OpenAI",
        key_setting: "OPENAI_API_KEY",
        base_url: "",
        default_model: "gpt-4o-mini",
    },
    ProviderSpec {
        id: ANTHROPIC,
        label: "Anthropic",
        key_setting: "ANTHROPIC_API_KEY",
        base_url: "",
        default_model: "claude-opus-5-5",
    },
    ProviderSpec {
        id: OPENCODE_GO,
        label: "OpenCode Go",
        key_setting: "OPENCODE_API_KEY",
        base_url: "https://opencode.ai/inference/go/openai/v1",
        default_model: "glm-5.4",
    },
    ProviderSpec {
        id: OPENAI_COMPATIBLE,
        label: "OpenAI-compatible",
        key_setting: "AGENTS_LLM_API_KEY",
        base_url: "",
        default_model: "",
    },
];

const OPENAI_API_URL: &str = "https://api.openai.com/v1";
const ANTHROPIC_API_URL: &str = "https://api.anthropic.com";
const ANTHROPIC_VERSION: &str = "2023-06-01";
const USER_AGENT: &str = "geoagents/0.1";

/// OpenCode Go asks for a stable session identifier to route and cache.
static SESSION_ID: Lazy<String> = Lazy::new(|| uuid::Uuid::new_v4().simple().to_string());

fn spec(provider: &str) -> Option<&'static ProviderSpec> {
    PROVIDERS.iter().find(|spec| spec.id == provider)
}

/// Lowercased provider, or an error naming the valid ones.
pub fn check_provider(provider: &str) -> Result<String> {
    let provider = if provider.is_empty() { OPENAI } else { provider }.trim().to_lowercase();
    if spec(&provider).is_none() {
        let valid: Vec<&str> = PROVIDERS.iter().map(|spec| spec.id).collect();
        bail!("Unknown AGENTS_LLM_PROVIDER '{provider}'. Use one of: {}", valid.join(", "));
    }
    Ok(provider)
}

fn env_provider(settings: &Settings) -> Result<String> {
    check_provider(&settings.llm_provider)
}

/// Provider key in the environment. The generic one counts for the provider of the environment.
pub fn env_api_key(settings: &Settings, provider: &str) -> String {
    let specific = match spec(provider).map(|spec| spec.key_setting) {
        Some("OPENAI_API_KEY") => settings.openai_api_key.as_str(),
        Some("ANTHROPIC_API_KEY") => settings.anthropic_api_key.as_str(),
        Some("OPENCODE_API_KEY") => settings.opencode_api_key.as_str(),
        Some("AGENTS_LLM_API_KEY") => settings.llm_api_key.as_str(),
        _ => "",
    };
    let generic = settings.llm_api_key.as_str();
    if env_provider(settings).is_ok_and(|env| env == provider) && !generic.is_empty() {
        return generic.to_string();
    }
    specific.to_string()
}

/// Default model of a provider ("" if it has none).
pub fn provider_default_model(provider: &str) -> &'static str {
    spec(provider).map(|spec| spec.default_model).unwrap_or("")
}

/// Name of the environment variable that holds the key of a provider.
pub fn provider_key_setting(provider: &str) -> &'static str {
    spec(provider).map(|spec| spec.key_setting).unwrap_or("")
}

/// Providers available, for the form of the viewer: `[{id, label,
/// default_model, default_base_url, needs_base_url, supports_effort,
/// key_setting, has_env_key}]`.
pub fn providers_catalog(settings: &Settings) -> Vec<Value> {
    PROVIDERS
        .iter()
        .map(|spec| {
            json!({
                "id": spec.id,
                "label": spec.label,
                "default_model": spec.default_model,
                "default_base_url": spec.base_url,
                "needs_base_url": spec.id == OPENAI_COMPATIBLE,
                "supports_effort": spec.id == ANTHROPIC,
                "key_setting": spec.key_setting,
                "has_env_key": !env_api_key(settings, spec.id).is_empty(),
            })
        })
        .collect()
}

fn env_config(settings: &Settings) -> Result<LlmConfig> {
    Ok(LlmConfig {
        provider: env_provider(settings)?,
        api_key: String::new(),
        base_url: settings.llm_base_url.clone(),
        model: settings.default_llm_model.clone(),
        effort: settings.llm_effort.clone(),
        source: "environment".into(),
    })
}

/// The `llm_settings` row saved from the viewer, or None. It never fails:
/// without the table (pending migration) or the database, the environment rules.
pub async fn stored_llm_settings(ctx: &Ctx) -> Option<LlmSettingsRow> {
    if !ctx.settings().llm_settings_from_db {
        return None;
    }
    LlmSettingsRow::get(ctx.db()).await.ok().flatten()
}

/// Configuration in force: ctx.llm_override, then the stored row (decrypted), then the environment.
pub async fn llm_config(ctx: &Ctx) -> Result<LlmConfig> {
    if let Some(config) = &ctx.llm_override {
        return Ok(config.clone());
    }
    if let Some(row) = stored_llm_settings(ctx).await.filter(|row| !row.provider.is_empty()) {
        return Ok(LlmConfig {
            provider: check_provider(&row.provider)?,
            api_key: secrets::decrypt(ctx.settings(), &row.api_key),
            base_url: row.base_url,
            model: row.model,
            effort: row.effort,
            source: "database".into(),
        });
    }
    env_config(ctx.settings())
}

/// Context that uses the current configuration with another model.
pub async fn with_model(ctx: &Ctx, model: &str) -> Result<Ctx> {
    let base = llm_config(ctx).await?;
    Ok(ctx.with_llm_override(LlmConfig { model: model.to_string(), ..base }))
}

fn config_model(cfg: &LlmConfig) -> Result<String> {
    let model = if cfg.model.is_empty() { provider_default_model(&cfg.provider) } else { cfg.model.as_str() };
    if model.is_empty() {
        bail!("AGENTS_DEFAULT_LLM_MODEL not configured");
    }
    Ok(model.to_string())
}

/// Model in force (configured or the provider default); error if none.
pub async fn default_model(ctx: &Ctx) -> Result<String> {
    config_model(&llm_config(ctx).await?)
}

/// Where and how to call the provider of a configuration.
struct Endpoint {
    provider: String,
    api_key: String,
    /// Without trailing slash.
    base_url: String,
    timeout: Duration,
    max_retries: u32,
}

fn seconds(value: f64, default: f64) -> Duration {
    let value = if value.is_finite() && value > 0.0 { value } else { default };
    Duration::from_secs_f64(value)
}

impl Endpoint {
    fn new(settings: &Settings, cfg: &LlmConfig) -> Result<Endpoint> {
        let spec = spec(&cfg.provider).ok_or_else(|| check_provider(&cfg.provider).unwrap_err())?;
        let api_key = if cfg.api_key.is_empty() { env_api_key(settings, spec.id) } else { cfg.api_key.clone() };
        if api_key.is_empty() {
            bail!("{} not configured", spec.key_setting);
        }
        let mut base_url = if cfg.base_url.is_empty() { spec.base_url.to_string() } else { cfg.base_url.clone() };
        if base_url.is_empty() {
            // The defaults of the SDKs, which also read these variables.
            base_url = match spec.id {
                OPENAI_COMPATIBLE => bail!("AGENTS_LLM_BASE_URL not configured"),
                ANTHROPIC => env_or("ANTHROPIC_BASE_URL", ANTHROPIC_API_URL),
                _ => env_or("OPENAI_BASE_URL", OPENAI_API_URL),
            };
        }
        Ok(Endpoint {
            provider: spec.id.to_string(),
            api_key,
            base_url: base_url.trim_end_matches('/').to_string(),
            timeout: seconds(settings.llm_timeout_seconds, 60.0),
            max_retries: settings.llm_max_retries,
        })
    }

    fn is_anthropic(&self) -> bool {
        self.provider == ANTHROPIC
    }

    fn url(&self, path: &str) -> String {
        if self.is_anthropic() {
            format!("{}/v1/{path}", self.base_url)
        } else {
            format!("{}/{path}", self.base_url)
        }
    }

    fn headers(&self) -> Result<HeaderMap> {
        let mut headers = HeaderMap::new();
        let mut set = |name: &'static str, value: &str| -> Result<()> {
            let value = HeaderValue::from_str(value).map_err(|_| anyhow!("invalid value for header {name}"))?;
            headers.insert(HeaderName::from_static(name), value);
            Ok(())
        };
        set("accept", "application/json")?;
        set("user-agent", USER_AGENT)?;
        if self.is_anthropic() {
            set("x-api-key", &self.api_key)?;
            set("anthropic-version", ANTHROPIC_VERSION)?;
        } else {
            set("authorization", &format!("Bearer {}", self.api_key))?;
            if self.provider == OPENCODE_GO {
                set("x-opencode-session", &SESSION_ID)?;
            }
        }
        Ok(headers)
    }
}

fn env_or(name: &str, default: &str) -> String {
    std::env::var(name).ok().filter(|value| !value.trim().is_empty()).unwrap_or_else(|| default.to_string())
}

/// Fails if the provider has no key (what building the SDK client does in Python).
pub async fn ensure_configured(ctx: &Ctx) -> Result<()> {
    let cfg = llm_config(ctx).await?;
    Endpoint::new(ctx.settings(), &cfg).map(|_| ())
}

// ── HTTP ───────────────────────────────────────────────────────────────────

/// Error answered by the provider, or raised while calling it.
#[derive(Debug, Clone)]
pub struct LlmHttpError {
    /// HTTP status; None for a connection error or a timeout.
    pub status: Option<u16>,
    /// Body of the answer, as text.
    pub body: String,
    message: String,
}

impl fmt::Display for LlmHttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for LlmHttpError {}

/// One HTTP client per runtime: it reuses the connection pool (no TLS
/// handshake on every call), and a pool never outlives the runtime that
/// drives its connections.
fn http_client() -> reqwest::Client {
    static CLIENTS: Lazy<Mutex<HashMap<tokio::runtime::Id, reqwest::Client>>> = Lazy::new(Default::default);
    let id = tokio::runtime::Handle::current().id();
    let mut clients = CLIENTS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if clients.len() > 64 && !clients.contains_key(&id) {
        clients.clear();
    }
    clients.entry(id).or_default().clone()
}

/// Statuses the SDKs retry: request timeout, conflict, rate limit and server errors.
fn should_retry(status: u16, headers: &HeaderMap) -> bool {
    match headers.get("x-should-retry").and_then(|value| value.to_str().ok()) {
        Some("true") => true,
        Some("false") => false,
        _ => matches!(status, 408 | 409 | 429) || status >= 500,
    }
}

/// Wait before a retry: what the server asks for when it is reasonable,
/// otherwise exponential backoff with jitter (0.5 s doubling, up to 8 s).
fn retry_delay(headers: Option<&HeaderMap>, retries_done: u32) -> Duration {
    let header = |name: &str| headers.and_then(|h| h.get(name)).and_then(|value| value.to_str().ok());
    let asked = header("retry-after-ms")
        .and_then(|ms| ms.trim().parse::<f64>().ok())
        .map(|ms| ms / 1000.0)
        .or_else(|| header("retry-after").and_then(|s| s.trim().parse::<f64>().ok()));
    if let Some(asked) = asked.filter(|s| *s > 0.0 && *s <= 60.0) {
        return Duration::from_secs_f64(asked);
    }
    let base = (0.5 * 2f64.powi(retries_done.min(16) as i32)).min(8.0);
    let jitter = 1.0 - 0.25 * rand::random::<f64>();
    Duration::from_secs_f64(base * jitter)
}

fn error_text(status: u16, body: &str) -> String {
    let body = body.trim();
    if body.is_empty() {
        format!("Error code: {status}")
    } else {
        format!("Error code: {status} - {}", geoagents_common::util::truncate_chars(body, 2000))
    }
}

/// Sends a request, retrying connection errors, timeouts and the statuses
/// the SDKs retry. Returns the body of a successful answer.
async fn send(
    endpoint: &Endpoint,
    method: reqwest::Method,
    url: &str,
    body: Option<&Value>,
    timeout: Duration,
    max_retries: u32,
) -> Result<String> {
    let client = http_client();
    let headers = endpoint.headers()?;
    let mut retries_done = 0;
    loop {
        let mut request = client.request(method.clone(), url).headers(headers.clone()).timeout(timeout);
        if let Some(body) = body {
            request = request.json(body);
        }
        let can_retry = retries_done < max_retries;
        let failure = match request.send().await {
            Ok(response) => {
                let status = response.status();
                let response_headers = response.headers().clone();
                match response.text().await {
                    Ok(text) if status.is_success() => return Ok(text),
                    Ok(text) => {
                        if can_retry && should_retry(status.as_u16(), &response_headers) {
                            Some(response_headers)
                        } else {
                            return Err(LlmHttpError {
                                status: Some(status.as_u16()),
                                message: error_text(status.as_u16(), &text),
                                body: text,
                            }
                            .into());
                        }
                    }
                    Err(err) if can_retry => {
                        tracing::debug!("LLM response interrupted, retrying: {err}");
                        None
                    }
                    Err(err) => return Err(transport_error(&err).into()),
                }
            }
            Err(err) if can_retry => {
                tracing::debug!("LLM request failed, retrying: {err}");
                None
            }
            Err(err) => return Err(transport_error(&err).into()),
        };
        tokio::time::sleep(retry_delay(failure.as_ref(), retries_done)).await;
        retries_done += 1;
    }
}

fn transport_error(err: &reqwest::Error) -> LlmHttpError {
    let message = if err.is_timeout() { "Request timed out.".to_string() } else { format!("Connection error: {err}") };
    LlmHttpError { status: None, body: String::new(), message }
}

fn http_error(err: &anyhow::Error) -> Option<&LlmHttpError> {
    err.downcast_ref::<LlmHttpError>()
}

// ── Models ─────────────────────────────────────────────────────────────────

/// OpenAI models that are not for chat: left out of the list of the viewer.
const NOT_CHAT_MODELS: [&str; 13] = [
    "embedding", "whisper", "tts", "dall-e", "image", "audio", "realtime", "moderation", "transcribe", "sora",
    "babbage", "davinci", "search",
];

/// Models the provider of the configuration in force offers, sorted.
pub async fn list_models(ctx: &Ctx, limit: usize) -> Result<Vec<String>> {
    let cfg = llm_config(ctx).await?;
    let endpoint = Endpoint::new(ctx.settings(), &cfg)?;
    let timeout = Duration::from_secs(20);

    let mut names: Vec<String> = Vec::new();
    let mut after: Option<String> = None;
    'pages: loop {
        let mut url = endpoint.url("models");
        if let Some(after) = &after {
            url = format!("{url}?after_id={after}");
        }
        let text = send(&endpoint, reqwest::Method::GET, &url, None, timeout, 0).await?;
        let page: Value = serde_json::from_str(&text).map_err(|err| anyhow!("invalid models response: {err}"))?;
        for model in page.get("data").and_then(Value::as_array).into_iter().flatten() {
            if let Some(name) = model.get("id").and_then(Value::as_str).filter(|name| !name.is_empty()) {
                names.push(name.to_string());
            }
            if names.len() >= limit {
                break 'pages;
            }
        }
        // Only Anthropic pages its list.
        let more = endpoint.is_anthropic() && page.get("has_more").is_some_and(truthy);
        match page.get("last_id").and_then(Value::as_str) {
            Some(last) if more => after = Some(last.to_string()),
            _ => break,
        }
    }

    if endpoint.provider == OPENAI {
        names.retain(|name| {
            let lower = name.to_lowercase();
            !NOT_CHAT_MODELS.iter().any(|part| lower.contains(part))
        });
    }
    names.sort();
    names.dedup();
    Ok(names)
}

// ── Usage ──────────────────────────────────────────────────────────────────

fn usage_int(obj: Option<&Value>, key: &str) -> i64 {
    match obj.and_then(|o| o.get(key)) {
        Some(Value::Number(n)) => n.as_i64().or_else(|| n.as_f64().map(|f| f.trunc() as i64)).unwrap_or(0),
        _ => 0,
    }
}

fn record_usage(ctx: &Ctx, response: &Value, model: &str, latency_ms: i64) {
    let Some(sink) = &ctx.usage else { return };
    let usage = response.get("usage").filter(|usage| usage.is_object());
    let (prompt, completion, cached);
    if usage.and_then(|u| u.get("input_tokens")).is_some_and(Value::is_number) {
        // Anthropic: input_tokens excludes what was read from or written to the cache.
        cached = usage_int(usage, "cache_read_input_tokens");
        prompt = usage_int(usage, "input_tokens") + cached + usage_int(usage, "cache_creation_input_tokens");
        completion = usage_int(usage, "output_tokens");
    } else {
        prompt = usage_int(usage, "prompt_tokens");
        completion = usage_int(usage, "completion_tokens");
        cached = usage_int(usage.and_then(|u| u.get("prompt_tokens_details")), "cached_tokens");
    }
    let call = json!({
        "model": model,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_tokens": cached,
        "latency_ms": latency_ms,
    });
    sink.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).push(call);
}

/// Totals of the calls collected in a usage sink:
/// `{calls, prompt_tokens, completion_tokens, cached_tokens, latency_ms}`.
pub fn summarize_llm_usage(calls: &[Value]) -> Value {
    let mut summary = json!({"calls": calls.len()});
    for key in ["prompt_tokens", "completion_tokens", "cached_tokens", "latency_ms"] {
        let total: i64 = calls.iter().map(|call| usage_int(Some(call), key)).sum();
        summary[key] = json!(total);
    }
    summary
}

// ── Chat completions ───────────────────────────────────────────────────────

// Optional parameters some models reject with a 400: reasoning models only
// take the default `temperature`, and not all of them accept a
// `response_format` with a schema. It is learnt from the first rejection and
// they are not sent to that model again.
static NO_TEMPERATURE_MODELS: Lazy<Mutex<HashSet<String>>> = Lazy::new(Default::default);
static NO_JSON_SCHEMA_MODELS: Lazy<Mutex<HashSet<String>>> = Lazy::new(Default::default);

fn learnt(set: &Mutex<HashSet<String>>, model: &str) -> bool {
    set.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).contains(model)
}

fn learn(set: &Mutex<HashSet<String>>, model: &str) {
    set.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).insert(model.to_string());
}

fn json_object_format() -> Value {
    json!({"type": "json_object"})
}

/// `temperature` or `response_format` if the 400 is due to one of them.
fn rejected_param(err: &anyhow::Error) -> &'static str {
    let Some(err) = http_error(err).filter(|err| err.status == Some(400)) else { return "" };
    let text = err.body.to_lowercase();
    if text.contains("temperature") {
        "temperature"
    } else if text.contains("response_format") || text.contains("json_schema") {
        "response_format"
    } else {
        ""
    }
}

fn uses_json_schema(body: &Value) -> bool {
    body.get("response_format").and_then(|format| format.get("type")).and_then(Value::as_str) == Some("json_schema")
}

fn parse_response(text: &str) -> Result<Value> {
    serde_json::from_str(text).map_err(|err| anyhow!("The provider returned an invalid response: {err}"))
}

/// A call under way: the endpoint, the model and how long to wait.
struct Call<'a> {
    ctx: &'a Ctx,
    endpoint: Endpoint,
    model: String,
    effort: String,
    timeout: Duration,
}

impl<'a> Call<'a> {
    async fn new(ctx: &'a Ctx, req: &ChatRequest<'_>) -> Result<Call<'a>> {
        let cfg = llm_config(ctx).await?;
        let endpoint = Endpoint::new(ctx.settings(), &cfg)?;
        let model = match req.model.filter(|model| !model.is_empty()) {
            Some(model) => model.to_string(),
            None => config_model(&cfg)?,
        };
        let timeout = req.timeout.map(|t| seconds(t, 60.0)).unwrap_or(endpoint.timeout);
        Ok(Call { ctx, endpoint, model, effort: cfg.effort, timeout })
    }

    async fn post(&self, path: &str, body: &Value) -> Result<Value> {
        let url = self.endpoint.url(path);
        let text =
            send(&self.endpoint, reqwest::Method::POST, &url, Some(body), self.timeout, self.endpoint.max_retries)
                .await?;
        parse_response(&text)
    }

    /// Chat completion of the OpenAI API. Returns the text of the answer.
    async fn chat(&self, req: &ChatRequest<'_>, response_format: Option<Value>) -> Result<Option<String>> {
        let mut body = json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": req.system_prompt},
                {"role": "user", "content": req.user_prompt},
            ],
            "temperature": req.temperature,
        });
        if let Some(format) = response_format {
            body["response_format"] = format;
        }
        let fields = body.as_object_mut().expect("object");
        if learnt(&NO_TEMPERATURE_MODELS, &self.model) {
            fields.shift_remove("temperature");
        }
        if learnt(&NO_JSON_SCHEMA_MODELS, &self.model) && uses_json_schema(&body) {
            body["response_format"] = json_object_format();
        }

        let started = Instant::now();
        let response = loop {
            match self.post("chat/completions", &body).await {
                Ok(response) => break response,
                Err(err) => {
                    let rejected = rejected_param(&err);
                    if rejected == "temperature" && body.get("temperature").is_some() {
                        learn(&NO_TEMPERATURE_MODELS, &self.model);
                        body.as_object_mut().expect("object").shift_remove("temperature");
                    } else if rejected == "response_format" && uses_json_schema(&body) {
                        learn(&NO_JSON_SCHEMA_MODELS, &self.model);
                        body["response_format"] = json_object_format();
                    } else {
                        return Err(err);
                    }
                }
            }
        };
        record_usage(self.ctx, &response, &self.model, geoagents_common::util::elapsed_ms(started));

        let message = response
            .get("choices")
            .and_then(|choices| choices.get(0))
            .and_then(|choice| choice.get("message"))
            .ok_or_else(|| anyhow!("The model returned no choices"))?;
        Ok(message.get("content").and_then(Value::as_str).map(str::to_string))
    }

    /// Call to Claude. `temperature` is not sent: current models reject it.
    /// `json_schema` is only passed with closed schemas, which is what
    /// `output_config.format` admits.
    async fn anthropic_text(&self, system_prompt: &str, user_prompt: &str, json_schema: Option<&Value>) -> Result<String> {
        let mut body = json!({
            "model": self.model,
            "max_tokens": ANTHROPIC_MAX_TOKENS,
            // The system prompt is stable between calls: it is cached.
            "system": [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": user_prompt}],
        });
        let mut output_config = json!({});
        if !self.effort.is_empty() {
            output_config["effort"] = json!(self.effort);
        }
        if let Some(schema) = json_schema.filter(|schema| truthy(schema)) {
            if !learnt(&NO_JSON_SCHEMA_MODELS, &self.model) {
                output_config["format"] = json!({"type": "json_schema", "schema": schema});
            }
        }
        if truthy(&output_config) {
            body["output_config"] = output_config.clone();
        }

        let started = Instant::now();
        let response = match self.post("messages", &body).await {
            Ok(response) => response,
            Err(err) => {
                let schema_rejected = output_config.get("format").is_some()
                    && http_error(&err).filter(|err| err.status == Some(400)).is_some_and(|err| {
                        let text = err.to_string().to_lowercase();
                        text.contains("output_config") || text.contains("schema")
                    });
                if !schema_rejected {
                    return Err(err);
                }
                learn(&NO_JSON_SCHEMA_MODELS, &self.model);
                output_config.as_object_mut().expect("object").shift_remove("format");
                if truthy(&output_config) {
                    body["output_config"] = output_config;
                } else {
                    body.as_object_mut().expect("object").shift_remove("output_config");
                }
                self.post("messages", &body).await?
            }
        };
        record_usage(self.ctx, &response, &self.model, geoagents_common::util::elapsed_ms(started));

        match response.get("stop_reason").and_then(Value::as_str) {
            Some("refusal") => bail!("The model declined to answer this request"),
            Some("max_tokens") => bail!("The model response was cut off by max_tokens"),
            _ => {}
        }
        Ok(response
            .get("content")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|block| block.get("text").and_then(Value::as_str))
            .collect())
    }
}

// ── Anthropic (Messages API) ───────────────────────────────────────────────

const ANTHROPIC_MAX_TOKENS: u32 = 16000;
const JSON_ONLY: &str = "\n\nReturn only the JSON object, with no text before or after it.";

/// JSON of a text answer, tolerating code fences and text around it.
pub fn parse_json(text: &str) -> Result<Value> {
    let text = text.trim();
    match serde_json::from_str(text) {
        Ok(value) => Ok(value),
        Err(err) => match (text.find('{'), text.rfind('}')) {
            (Some(start), Some(end)) if end > start => Ok(serde_json::from_str(&text[start..=end])?),
            _ => Err(err.into()),
        },
    }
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
///
/// With `json_schema`, structured outputs are requested; if the model does
/// not support them it falls back to free JSON mode. `strict` demands a
/// closed schema (`additionalProperties: false` and every property in
/// `required`).
pub async fn chat_completion_json(ctx: &Ctx, req: ChatRequest<'_>) -> Result<Value> {
    let call = Call::new(ctx, &req).await?;
    let schema = req.json_schema.filter(|schema| truthy(schema));
    let structured = schema.is_some() && ctx.settings().llm_structured_outputs;

    if call.endpoint.is_anthropic() {
        // Claude only accepts closed schemas; with an open one (the plan,
        // whose args depend on the tool) JSON is asked for by instruction.
        let use_schema = structured && req.strict;
        let text = if use_schema {
            call.anthropic_text(req.system_prompt, req.user_prompt, schema).await?
        } else {
            let system_prompt = format!("{}{JSON_ONLY}", req.system_prompt);
            call.anthropic_text(&system_prompt, req.user_prompt, None).await?
        };
        return parse_json(&text);
    }

    let response_format = match schema.filter(|_| structured) {
        Some(schema) => json!({
            "type": "json_schema",
            "json_schema": {"name": req.schema_name, "schema": schema, "strict": req.strict},
        }),
        None => json_object_format(),
    };
    let content = call.chat(&req, Some(response_format)).await?;
    parse_json(content.as_deref().filter(|text| !text.is_empty()).unwrap_or("{}"))
}

pub async fn chat_completion_text(ctx: &Ctx, req: ChatRequest<'_>) -> Result<String> {
    let call = Call::new(ctx, &req).await?;
    if call.endpoint.is_anthropic() {
        return call.anthropic_text(req.system_prompt, req.user_prompt, None).await;
    }
    Ok(call.chat(&req, None).await?.unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_json_leniently() {
        assert_eq!(parse_json(" {\"a\": 1} ").unwrap(), json!({"a": 1}));
        assert_eq!(
            parse_json("```json\n{\"steps\": [{\"type\": \"final\"}]}\n```").unwrap(),
            json!({"steps": [{"type": "final"}]})
        );
        assert_eq!(parse_json("Here it is: {\"a\": {\"b\": 2}} done").unwrap(), json!({"a": {"b": 2}}));
        assert!(parse_json("").is_err());
        assert!(parse_json("no json").is_err());
        assert!(parse_json("} {").is_err());
    }

    #[test]
    fn usage_totals() {
        let calls = vec![
            json!({"model": "m", "prompt_tokens": 10, "completion_tokens": 2, "cached_tokens": 4, "latency_ms": 100}),
            json!({"model": "m", "prompt_tokens": 5, "completion_tokens": null, "latency_ms": 50}),
        ];
        assert_eq!(
            summarize_llm_usage(&calls).to_string(),
            r#"{"calls":2,"prompt_tokens":15,"completion_tokens":2,"cached_tokens":4,"latency_ms":150}"#
        );
        assert_eq!(summarize_llm_usage(&[])["calls"], 0);
    }

    #[test]
    fn providers_and_retry_policy() {
        assert_eq!(check_provider("").unwrap(), "openai");
        assert_eq!(check_provider(" Anthropic ").unwrap(), "anthropic");
        assert_eq!(
            check_provider("nope").unwrap_err().to_string(),
            "Unknown AGENTS_LLM_PROVIDER 'nope'. Use one of: openai, anthropic, opencode-go, openai-compatible"
        );
        assert_eq!(provider_default_model("anthropic"), "claude-opus-5-5");
        assert_eq!(provider_default_model("opencode-go"), "glm-5.4");
        assert_eq!(provider_default_model("openai-compatible"), "");

        let mut headers = HeaderMap::new();
        assert!(should_retry(429, &headers) && should_retry(503, &headers) && should_retry(408, &headers));
        assert!(!should_retry(400, &headers) && !should_retry(404, &headers));
        headers.insert("x-should-retry", HeaderValue::from_static("false"));
        assert!(!should_retry(500, &headers));
        headers.insert("retry-after-ms", HeaderValue::from_static("20"));
        assert_eq!(retry_delay(Some(&headers), 0), Duration::from_millis(20));
        let backoff = retry_delay(None, 1);
        assert!(backoff >= Duration::from_millis(750) && backoff <= Duration::from_secs(1), "{backoff:?}");
        assert!(retry_delay(None, 10) <= Duration::from_secs(8));
    }
}
