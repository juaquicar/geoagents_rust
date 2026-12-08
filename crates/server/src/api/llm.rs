//! `/api/llm/`: LLM configuration from the viewer — provider, key, model and
//! a real test before saving. Port of agents_llm/views.py.
//!
//! Any user can read the state; changing the configuration, listing models or
//! launching the test is for staff only, because they use the key of the
//! server and make it call the given URL.

use std::time::Instant;

use axum::extract::State;
use axum::http::{Method, StatusCode};
use geoagents_common::access::is_agent_admin;
use geoagents_common::models::{LlmSettingsRow, User, LLM_SETTINGS_ID};
use geoagents_common::util::{elapsed_ms, truncate_chars};
use geoagents_common::{secrets, Ctx, LlmConfig};
use geoagents_llm::client::{self as llm_client, ChatRequest};
use geoagents_llm::evals::{load_suite, run_suite, SuiteOptions};
use serde_json::{json, Value};

use super::options_response;
use crate::auth::require_user;
use crate::resp::{self, py_str_or_empty, Fail, HttpResult, Req};
use crate::AppState;

const EFFORTS: [&str; 6] = ["", "low", "medium", "high", "xhigh", "max"];
const ERROR_MAX_CHARS: usize = 600;
const STAFF_ONLY: &str = "Only staff users can change or test the LLM configuration.";

fn error_text(err: &anyhow::Error) -> String {
    let text = format!("{err:#}");
    let text = text.trim();
    truncate_chars(if text.is_empty() { "Error" } else { text }, ERROR_MAX_CHARS)
}

fn clean(data: &Value, key: &str) -> String {
    py_str_or_empty(data.get(key)).trim().to_string()
}

/// The stored settings with the key in plain text, if the database is used.
async fn stored_llm_settings(state: &AppState) -> Option<LlmSettingsRow> {
    if !state.settings().llm_settings_from_db {
        return None;
    }
    let mut row = LlmSettingsRow::get(state.db()).await.ok().flatten()?;
    row.api_key = secrets::decrypt(state.settings(), &row.api_key);
    Some(row)
}

/// Configuration described by the form. Without key, the stored one is used
/// if it still points to the same provider and URL (a stored key is never
/// sent to another destination), or the one of the environment.
async fn candidate_config(state: &AppState, data: &Value) -> anyhow::Result<LlmConfig> {
    let provider = llm_client::check_provider(&clean(data, "provider"))?;
    let base_url = clean(data, "base_url");
    let effort = clean(data, "effort").to_lowercase();
    if !EFFORTS.contains(&effort.as_str()) {
        anyhow::bail!("Unknown effort '{effort}'");
    }
    let lower_url = base_url.to_lowercase();
    if !base_url.is_empty() && !lower_url.starts_with("http://") && !lower_url.starts_with("https://") {
        anyhow::bail!("base_url must start with http:// or https://");
    }

    let mut api_key = clean(data, "api_key");
    if api_key.is_empty() {
        if let Some(stored) = stored_llm_settings(state).await {
            if !stored.api_key.is_empty() && stored.provider == provider && stored.base_url == base_url {
                api_key = stored.api_key;
            }
        }
    }
    Ok(LlmConfig { provider, api_key, base_url, model: clean(data, "model"), effort, source: "override".into() })
}

async fn settings_payload(state: &AppState, user: &User) -> anyhow::Result<Value> {
    let cfg = llm_client::llm_config(&state.ctx()).await?;
    let default_model = llm_client::provider_default_model(&cfg.provider);
    let env_key = llm_client::env_api_key(state.settings(), &cfg.provider);
    Ok(json!({
        "provider": cfg.provider,
        "model": cfg.model,
        "effective_model": if cfg.model.is_empty() { default_model } else { cfg.model.as_str() },
        "base_url": cfg.base_url,
        "effort": cfg.effort,
        // Own stored key / some usable key (stored or of the environment).
        "has_api_key": !cfg.api_key.is_empty(),
        "configured": !cfg.api_key.is_empty() || !env_key.is_empty(),
        "source": cfg.source,
        "can_manage": is_agent_admin(user),
        "providers": llm_client::providers_catalog(state.settings()),
    }))
}

/// Staff for anything that is not a read.
async fn staff_write(state: &AppState, req: &Req) -> Result<User, Fail> {
    let user = require_user(state, &req.headers).await?;
    let safe = matches!(req.method, Method::GET | Method::HEAD | Method::OPTIONS);
    if !safe && !is_agent_admin(&user) {
        return Err(Fail(resp::permission_denied(Some(STAFF_ONLY))));
    }
    Ok(user)
}

/// GET, PUT and DELETE `/api/llm/settings/`.
pub async fn settings(State(state): State<AppState>, req: Req) -> HttpResult {
    const ALLOW: &str = "GET, PUT, DELETE, HEAD, OPTIONS";
    let user = staff_write(&state, &req).await?;
    match req.method {
        Method::GET | Method::HEAD => {}
        Method::PUT => {
            let cfg = match candidate_config(&state, &req.data()?).await {
                Ok(cfg) => cfg,
                Err(err) => return Ok(resp::error(StatusCode::BAD_REQUEST, &error_text(&err))),
            };
            if cfg.provider == llm_client::OPENAI_COMPATIBLE && cfg.base_url.is_empty() {
                return Ok(resp::error(StatusCode::BAD_REQUEST, "base_url is required for openai-compatible"));
            }
            sqlx::query(
                "INSERT INTO llm_settings (id, provider, api_key, base_url, model, effort, updated_at, updated_by) \
                 VALUES ($1, $2, $3, $4, $5, $6, now(), $7) \
                 ON CONFLICT (id) DO UPDATE SET provider = EXCLUDED.provider, api_key = EXCLUDED.api_key, \
                 base_url = EXCLUDED.base_url, model = EXCLUDED.model, effort = EXCLUDED.effort, \
                 updated_at = now(), updated_by = EXCLUDED.updated_by",
            )
            .bind(LLM_SETTINGS_ID)
            .bind(&cfg.provider)
            .bind(secrets::encrypt(state.settings(), &cfg.api_key))
            .bind(&cfg.base_url)
            .bind(&cfg.model)
            .bind(&cfg.effort)
            .bind(user.id)
            .execute(state.db())
            .await?;
        }
        // Back to the configuration of the environment variables.
        Method::DELETE => {
            sqlx::query("DELETE FROM llm_settings").execute(state.db()).await?;
        }
        Method::OPTIONS => return Ok(options_response("Llm Settings", ALLOW)),
        _ => return Ok(resp::method_not_allowed(&req.method, ALLOW)),
    }
    Ok(resp::ok(&settings_payload(&state, &user).await?))
}

/// User and form data of the POST-only endpoints, or the answer to give.
async fn staff_post(state: &AppState, req: &Req, name: &str) -> Result<Result<Value, axum::response::Response>, Fail> {
    const ALLOW: &str = "POST, OPTIONS";
    staff_write(state, req).await?;
    Ok(match req.method {
        Method::POST => Ok(req.data()?),
        Method::OPTIONS => Err(options_response(name, ALLOW)),
        _ => Err(resp::method_not_allowed(&req.method, ALLOW)),
    })
}

/// `POST /api/llm/models/`: models offered by the provider of the form.
pub async fn models(State(state): State<AppState>, req: Req) -> HttpResult {
    let data = match staff_post(&state, &req, "Llm Models").await? {
        Ok(data) => data,
        Err(response) => return Ok(response),
    };
    let listed = async {
        let cfg = candidate_config(&state, &data).await?;
        llm_client::list_models(&state.ctx().with_llm_override(cfg), 500).await
    }
    .await;
    Ok(resp::ok(&match listed {
        Ok(models) => json!({"ok": true, "models": models}),
        Err(err) => json!({"ok": false, "error": error_text(&err), "models": []}),
    }))
}

fn test_schema() -> Value {
    json!({
        "type": "object",
        "properties": {"ok": {"type": "boolean"}, "model": {"type": "string"}},
        "required": ["ok", "model"],
        "additionalProperties": false,
    })
}

struct TestOutcome {
    provider: String,
    model: String,
    reply: Value,
    usage: Value,
}

async fn run_connection_test(state: &AppState, data: &Value) -> anyhow::Result<TestOutcome> {
    let cfg = candidate_config(state, data).await?;
    let provider = cfg.provider.clone();
    let (ctx, calls) = state.ctx().with_llm_override(cfg).collecting_usage();
    let model = llm_client::default_model(&ctx).await?;
    let schema = test_schema();
    let reply = llm_client::chat_completion_json(
        &ctx,
        ChatRequest {
            temperature: 0.0,
            timeout: Some(45.0),
            json_schema: Some(&schema),
            schema_name: "connection_test",
            strict: true,
            ..ChatRequest::new(
                "You are a connection test. Answer with the JSON object asked for.",
                "Return {\"ok\": true, \"model\": \"<the name of the model you are>\"}.",
            )
        },
    )
    .await?;
    let calls = calls.lock().map(|calls| calls.clone()).unwrap_or_default();
    Ok(TestOutcome { provider, model, reply, usage: llm_client::summarize_llm_usage(&calls) })
}

/// `POST /api/llm/test/`: one real call with the configuration of the form,
/// along the same path the planner and the synthesizer use (JSON answer with
/// schema), to know before saving whether the model works.
pub async fn test(State(state): State<AppState>, req: Req) -> HttpResult {
    let data = match staff_post(&state, &req, "Llm Test").await? {
        Ok(data) => data,
        Err(response) => return Ok(response),
    };
    let started = Instant::now();
    Ok(resp::ok(&match run_connection_test(&state, &data).await {
        Err(err) => json!({"ok": false, "error": error_text(&err), "latency_ms": elapsed_ms(started)}),
        Ok(outcome) => json!({
            "ok": outcome.reply.get("ok") == Some(&Value::Bool(true)),
            "provider": outcome.provider,
            "model": outcome.model,
            "reply": outcome.reply,
            "latency_ms": elapsed_ms(started),
            "prompt_tokens": outcome.usage["prompt_tokens"],
            "completion_tokens": outcome.usage["completion_tokens"],
        }),
    }))
}

async fn run_evals(state: &AppState, data: &Value) -> anyhow::Result<(String, String, Value)> {
    let cfg = candidate_config(state, data).await?;
    let provider = cfg.provider.clone();
    let suite = load_suite(&state.settings().planner_evals_path)?;
    let ctx: Ctx = state.ctx().with_llm_override(cfg);
    let model = llm_client::default_model(&ctx).await?;
    llm_client::ensure_configured(&ctx).await?;
    let workers = state.settings().planner_evals_workers;
    // The future of run_suite cannot be proved `Send` by the compiler (a
    // higher-ranked closure inside it), so it is driven from a blocking
    // thread instead of from the handler.
    let runtime = tokio::runtime::Handle::current();
    let report = tokio::task::spawn_blocking(move || {
        let options = SuiteOptions { only: None, repeat: 1, workers, on_result: None };
        runtime.block_on(run_suite(&ctx, &suite, options))
    })
    .await??;
    Ok((provider, model, report))
}

/// `POST /api/llm/evals/`: runs the planner evaluation suite with the
/// configuration of the form — not whether the model answers, but whether it
/// plans well. One LLM call per case (in parallel); nothing is stored.
pub async fn evals(State(state): State<AppState>, req: Req) -> HttpResult {
    let data = match staff_post(&state, &req, "Llm Evals").await? {
        Ok(data) => data,
        Err(response) => return Ok(response),
    };
    let started = Instant::now();
    Ok(resp::ok(&match run_evals(&state, &data).await {
        Err(err) => json!({"ok": false, "error": error_text(&err)}),
        Ok((provider, model, report)) => {
            let results: Vec<Value> = report["results"]
                .as_array()
                .map(|results| {
                    results
                        .iter()
                        .map(|result| {
                            json!({
                                "id": result["id"], "goal": result["goal"], "passed": result["passed"],
                                "failures": result["failures"], "tools": result["tools"],
                                "latency_ms": result["latency_ms"],
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            json!({
                "ok": true,
                "provider": provider,
                "model": model,
                "duration_ms": elapsed_ms(started),
                "summary": report["summary"],
                "results": results,
            })
        }
    }))
}
