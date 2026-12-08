//! The LLM client against a local server that plays the provider: what is
//! sent to each API, the fallbacks when a model rejects a parameter, the
//! retries and where the configuration comes from.

mod support;

use geoagents_common::{secrets, Ctx, Settings};
use geoagents_llm::client::{
    chat_completion_json, chat_completion_text, default_model, ensure_configured, list_models, llm_config,
    providers_catalog, summarize_llm_usage, with_model, ChatRequest, LlmHttpError,
};
use geoagents_llm::schemas::synthesis_schema;
use serde_json::{json, Value};
use support::{llm, offline_ctx, FakeLlm, Reply, TestSchema};

fn settings() -> Settings {
    support::settings().expect("settings")
}

/// Context that talks to `server` as `provider` with `model`.
fn ctx_for(provider: &str, server: &FakeLlm, model: &str) -> Ctx {
    offline_ctx(settings()).with_llm_override(llm(provider, &format!("{}/v1", server.url), model))
}

fn anthropic_ctx(server: &FakeLlm, model: &str, effort: &str) -> Ctx {
    let mut config = llm("anthropic", &server.url, model);
    config.effort = effort.to_string();
    offline_ctx(settings()).with_llm_override(config)
}

// ── OpenAI-style providers ─────────────────────────────────────────────────

#[tokio::test]
async fn openai_request_carries_the_schema_and_usage_is_recorded() {
    let server = FakeLlm::start().await;
    server.push(Reply::openai(r#"{"final_text": "hola"}"#));
    let (ctx, usage) = ctx_for("openai", &server, "gpt-shape").collecting_usage();
    let schema = synthesis_schema();

    let request =
        ChatRequest { json_schema: Some(&schema), schema_name: "synthesis", strict: true, ..ChatRequest::new("s", "u") };
    assert_eq!(chat_completion_json(&ctx, request).await.unwrap(), json!({"final_text": "hola"}));

    let received = server.received();
    assert_eq!(received.len(), 1);
    let sent = &received[0];
    assert_eq!((sent.method.as_str(), sent.path.as_str()), ("POST", "/v1/chat/completions"));
    assert_eq!(sent.header("authorization"), Some("Bearer test-key"));
    assert_eq!(sent.header("content-type"), Some("application/json"));
    assert!(sent.header("user-agent").unwrap().starts_with("geoagents/"));
    assert_eq!(sent.header("x-opencode-session"), None);
    assert_eq!(
        sent.body,
        json!({
            "model": "gpt-shape",
            "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            "temperature": 0.2,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "synthesis", "schema": schema, "strict": true},
            },
        })
    );

    let calls = usage.lock().unwrap().clone();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["model"], "gpt-shape");
    assert_eq!((&calls[0]["prompt_tokens"], &calls[0]["completion_tokens"], &calls[0]["cached_tokens"]), (&json!(120), &json!(30), &json!(100)));
    assert_eq!(summarize_llm_usage(&calls)["calls"], 1);
}

#[tokio::test]
async fn without_schema_it_stays_in_json_object_mode_and_text_has_no_format() {
    let server = FakeLlm::start().await;
    server.push(Reply::openai("```json\n{\"a\": 1}\n```")).push(Reply::openai("")).push(Reply::openai("plain text"));
    let ctx = ctx_for("openai-compatible", &server, "local-model");

    assert_eq!(chat_completion_json(&ctx, ChatRequest::new("s", "u")).await.unwrap(), json!({"a": 1}));
    // An empty answer is an empty object, as `content or "{}"`.
    assert_eq!(chat_completion_json(&ctx, ChatRequest::new("s", "u")).await.unwrap(), json!({}));
    let request = ChatRequest { temperature: 0.7, model: Some("another"), ..ChatRequest::new("s", "u") };
    assert_eq!(chat_completion_text(&ctx, request).await.unwrap(), "plain text");

    let bodies = server.bodies();
    assert_eq!(bodies[0]["response_format"], json!({"type": "json_object"}));
    assert_eq!(bodies[2].get("response_format"), None);
    assert_eq!((&bodies[2]["model"], &bodies[2]["temperature"]), (&json!("another"), &json!(0.7)));
}

#[tokio::test]
async fn structured_outputs_can_be_switched_off() {
    let server = FakeLlm::start().await;
    server.push(Reply::openai("{}"));
    let mut settings = settings();
    settings.llm_structured_outputs = false;
    let ctx = offline_ctx(settings).with_llm_override(llm("openai", &format!("{}/v1", server.url), "gpt-off"));
    let schema = synthesis_schema();
    chat_completion_json(&ctx, ChatRequest { json_schema: Some(&schema), ..ChatRequest::new("s", "u") }).await.unwrap();
    assert_eq!(server.bodies()[0]["response_format"], json!({"type": "json_object"}));
}

#[tokio::test]
async fn retries_without_temperature_and_remembers_the_model() {
    let server = FakeLlm::start().await;
    server
        .push(Reply::error(400, "Unsupported value: 'temperature' does not support 0.1 with this model."))
        .push(Reply::openai("{}"))
        .push(Reply::openai("{}"));
    let ctx = ctx_for("openai", &server, "modelo-razonador");
    let request = || ChatRequest { temperature: 0.1, ..ChatRequest::new("s", "u") };

    chat_completion_json(&ctx, request()).await.unwrap();
    // The next call no longer sends it: there is no 400 per request.
    chat_completion_json(&ctx, request()).await.unwrap();

    let bodies = server.bodies();
    assert_eq!(bodies.len(), 3);
    assert_eq!(bodies[0]["temperature"], json!(0.1));
    assert_eq!(bodies[1].get("temperature"), None);
    assert_eq!(bodies[2].get("temperature"), None);
    assert_eq!(bodies[1]["messages"], bodies[0]["messages"]);
}

#[tokio::test]
async fn other_errors_are_not_swallowed() {
    let server = FakeLlm::start().await;
    server.push(Reply::error(400, "bad messages"));
    let ctx = ctx_for("openai", &server, "modelo-estricto");
    let err = chat_completion_json(&ctx, ChatRequest::new("s", "u")).await.unwrap_err();
    assert_eq!(server.received().len(), 1);
    let http = err.downcast_ref::<LlmHttpError>().expect("provider error");
    assert_eq!(http.status, Some(400));
    assert!(err.to_string().starts_with("Error code: 400 - ") && err.to_string().contains("bad messages"), "{err}");
}

#[tokio::test]
async fn model_without_structured_outputs_falls_back_and_is_remembered() {
    let server = FakeLlm::start().await;
    server
        .push(Reply::error(400, "response_format json_schema is not supported"))
        .push(Reply::openai(r#"{"final_text": "hola"}"#))
        .push(Reply::openai(r#"{"final_text": "hola"}"#));
    let ctx = ctx_for("openai", &server, "modelo-antiguo");
    let schema = synthesis_schema();
    let request = || ChatRequest { json_schema: Some(&schema), ..ChatRequest::new("s", "u") };

    assert_eq!(chat_completion_json(&ctx, request()).await.unwrap(), json!({"final_text": "hola"}));
    chat_completion_json(&ctx, request()).await.unwrap();

    let formats: Vec<Value> = server.bodies().iter().map(|body| body["response_format"]["type"].clone()).collect();
    assert_eq!(formats, [json!("json_schema"), json!("json_object"), json!("json_object")]);
}

#[tokio::test]
async fn opencode_go_sends_its_session_header() {
    let server = FakeLlm::start().await;
    server.push(Reply::openai("{}"));
    // No model: the default of the provider.
    let ctx = ctx_for("opencode-go", &server, "");
    chat_completion_json(&ctx, ChatRequest::new("s", "u")).await.unwrap();
    let sent = &server.received()[0];
    assert!(sent.header("x-opencode-session").is_some_and(|session| !session.is_empty()));
    assert!(sent.header("user-agent").unwrap().starts_with("geoagents/"));
    assert_eq!(sent.body["model"], "glm-5.4");
}

// ── Retries ────────────────────────────────────────────────────────────────

#[tokio::test]
async fn rate_limits_and_server_errors_are_retried() {
    let server = FakeLlm::start().await;
    server
        .push(Reply::error(429, "slow down").with_header("retry-after-ms", "5"))
        .push(Reply::error(503, "overloaded").with_header("retry-after-ms", "5"))
        .push(Reply::openai(r#"{"ok": true}"#));
    let mut settings = settings();
    settings.llm_max_retries = 2;
    let ctx = offline_ctx(settings).with_llm_override(llm("openai", &format!("{}/v1", server.url), "gpt-retry"));
    assert_eq!(chat_completion_json(&ctx, ChatRequest::new("s", "u")).await.unwrap(), json!({"ok": true}));
    assert_eq!(server.received().len(), 3);
}

#[tokio::test]
async fn retries_stop_at_max_retries_and_skip_client_errors() {
    let server = FakeLlm::with(|_| Reply::error(500, "boom").with_header("retry-after-ms", "5")).await;
    let mut settings = settings();
    settings.llm_max_retries = 2;
    let ctx = offline_ctx(settings).with_llm_override(llm("openai", &format!("{}/v1", server.url), "gpt-down"));
    let err = chat_completion_json(&ctx, ChatRequest::new("s", "u")).await.unwrap_err();
    assert_eq!(err.downcast_ref::<LlmHttpError>().unwrap().status, Some(500));
    assert_eq!(server.received().len(), 3);

    // A 401 is final, and so is what the server says not to retry.
    let server = FakeLlm::start().await;
    server.push(Reply::error(401, "bad key")).push(Reply::error(503, "no").with_header("x-should-retry", "false"));
    let ctx = ctx.with_llm_override(llm("openai", &format!("{}/v1", server.url), "gpt-denied"));
    for status in [401, 503] {
        let err = chat_completion_json(&ctx, ChatRequest::new("s", "u")).await.unwrap_err();
        assert_eq!(err.downcast_ref::<LlmHttpError>().unwrap().status, Some(status));
    }
    assert_eq!(server.received().len(), 2);
}

#[tokio::test]
async fn connection_errors_and_timeouts_are_reported() {
    let ctx = offline_ctx(settings()).with_llm_override(llm("openai", "http://127.0.0.1:1/v1", "gpt-nowhere"));
    let err = chat_completion_json(&ctx, ChatRequest::new("s", "u")).await.unwrap_err();
    let http = err.downcast_ref::<LlmHttpError>().expect("transport error");
    assert_eq!(http.status, None);
    assert!(err.to_string().starts_with("Connection error"), "{err}");

    // A server that accepts and never answers.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let ctx = ctx.with_llm_override(llm("openai", &url, "gpt-silent"));
    let request = ChatRequest { timeout: Some(0.2), ..ChatRequest::new("s", "u") };
    let err = chat_completion_json(&ctx, request).await.unwrap_err();
    assert_eq!(err.to_string(), "Request timed out.");
    drop(listener);
}

// ── Anthropic ──────────────────────────────────────────────────────────────

#[tokio::test]
async fn anthropic_strict_schema_goes_through_output_config() {
    let server = FakeLlm::start().await;
    server.push(Reply::anthropic(r#"{"final_text": "ok"}"#, "end_turn"));
    let (ctx, usage) = anthropic_ctx(&server, "claude-shape", "").collecting_usage();
    let schema = synthesis_schema();

    let request = ChatRequest { json_schema: Some(&schema), strict: true, ..ChatRequest::new("rules", "{}") };
    assert_eq!(chat_completion_json(&ctx, request).await.unwrap(), json!({"final_text": "ok"}));

    let sent = &server.received()[0];
    assert_eq!((sent.method.as_str(), sent.path.as_str()), ("POST", "/v1/messages"));
    assert_eq!(sent.header("x-api-key"), Some("test-key"));
    assert_eq!(sent.header("anthropic-version"), Some("2023-06-01"));
    assert_eq!(sent.header("authorization"), None);
    assert_eq!(
        sent.body,
        json!({
            "model": "claude-shape",
            "max_tokens": 16000,
            "system": [{"type": "text", "text": "rules", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": "{}"}],
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        })
    );
    // prompt_tokens includes what was read from and written to the cache, as in OpenAI.
    let calls = usage.lock().unwrap().clone();
    assert_eq!(calls[0]["prompt_tokens"], 1000);
    assert_eq!(calls[0]["cached_tokens"], 900);
    assert_eq!(calls[0]["completion_tokens"], 7);
}

#[tokio::test]
async fn anthropic_open_schema_is_requested_by_instruction_and_parsed_leniently() {
    let server = FakeLlm::start().await;
    server.push(Reply::anthropic("```json\n{\"steps\": [{\"type\": \"final\"}]}\n```", "end_turn"));
    let ctx = anthropic_ctx(&server, "claude-open", "");
    let schema = json!({"type": "object"});
    let request = ChatRequest { json_schema: Some(&schema), strict: false, ..ChatRequest::new("rules", "{}") };
    assert_eq!(chat_completion_json(&ctx, request).await.unwrap(), json!({"steps": [{"type": "final"}]}));

    let body = &server.bodies()[0];
    assert_eq!(body.get("output_config"), None);
    assert_eq!(body.get("temperature"), None);
    assert_eq!(
        body["system"][0]["text"],
        "rules\n\nReturn only the JSON object, with no text before or after it."
    );
}

#[tokio::test]
async fn anthropic_effort_default_model_and_text_calls() {
    let server = FakeLlm::start().await;
    server.push(Reply::anthropic("{}", "end_turn")).push(Reply::anthropic("hello", "end_turn"));
    let ctx = anthropic_ctx(&server, "", "low");
    chat_completion_json(&ctx, ChatRequest::new("rules", "{}")).await.unwrap();
    assert_eq!(chat_completion_text(&ctx, ChatRequest::new("rules", "hi")).await.unwrap(), "hello");

    let bodies = server.bodies();
    assert_eq!(bodies[0]["output_config"], json!({"effort": "low"}));
    assert_eq!(bodies[0]["model"], "claude-opus-5-5");
    // A text call adds no JSON instruction.
    assert_eq!(bodies[1]["system"][0]["text"], "rules");
}

#[tokio::test]
async fn anthropic_refusal_and_cut_answers_are_errors() {
    let server = FakeLlm::start().await;
    server.push(Reply::anthropic("", "refusal")).push(Reply::anthropic("{\"a\":", "max_tokens"));
    let ctx = anthropic_ctx(&server, "claude-stops", "");
    let err = chat_completion_json(&ctx, ChatRequest::new("rules", "{}")).await.unwrap_err();
    assert!(err.to_string().contains("declined"), "{err}");
    let err = chat_completion_json(&ctx, ChatRequest::new("rules", "{}")).await.unwrap_err();
    assert!(err.to_string().contains("max_tokens"), "{err}");
}

#[tokio::test]
async fn anthropic_model_that_rejects_the_schema_falls_back_and_is_remembered() {
    let server = FakeLlm::start().await;
    server
        .push(Reply::json(400, json!({"type": "error", "error": {"message": "output_config.format: not supported"}})))
        .push(Reply::anthropic(r#"{"final_text": "a"}"#, "end_turn"))
        .push(Reply::anthropic(r#"{"final_text": "b"}"#, "end_turn"));
    let ctx = anthropic_ctx(&server, "claude-antiguo", "high");
    let schema = synthesis_schema();
    let request = || ChatRequest { json_schema: Some(&schema), strict: true, ..ChatRequest::new("rules", "{}") };

    assert_eq!(chat_completion_json(&ctx, request()).await.unwrap(), json!({"final_text": "a"}));
    assert_eq!(chat_completion_json(&ctx, request()).await.unwrap(), json!({"final_text": "b"}));

    let configs: Vec<Value> = server.bodies().iter().map(|body| body["output_config"].clone()).collect();
    assert_eq!(configs[0], json!({"effort": "high", "format": {"type": "json_schema", "schema": schema}}));
    assert_eq!(configs[1], json!({"effort": "high"}));
    assert_eq!(configs[2], json!({"effort": "high"}));
}

// ── Models ─────────────────────────────────────────────────────────────────

#[tokio::test]
async fn models_are_listed_sorted_and_without_the_non_chat_ones() {
    let models = |names: &[&str]| json!({"data": names.iter().map(|name| json!({"id": name})).collect::<Vec<_>>()});
    let server = FakeLlm::start().await;
    server
        .push(Reply::json(200, models(&["gpt-b", "text-embedding-3", "whisper-1", "gpt-a", "gpt-b", "dall-e-3"])))
        .push(Reply::json(200, models(&["z-embedding", "llama", "a"])))
        .push(Reply::error(401, "bad key"));

    let ctx = ctx_for("openai", &server, "");
    assert_eq!(list_models(&ctx, 200).await.unwrap(), ["gpt-a", "gpt-b"]);
    // Only OpenAI lists models that are not for chat.
    let ctx = ctx_for("openai-compatible", &server, "");
    assert_eq!(list_models(&ctx, 200).await.unwrap(), ["a", "llama", "z-embedding"]);
    assert!(list_models(&ctx, 200).await.unwrap_err().to_string().contains("bad key"));

    let received = server.received();
    assert_eq!((received[0].method.as_str(), received[0].path.as_str()), ("GET", "/v1/models"));
    assert_eq!(received[0].header("authorization"), Some("Bearer test-key"));
}

#[tokio::test]
async fn anthropic_models_are_paged_up_to_the_limit() {
    let server = FakeLlm::start().await;
    server
        .push(Reply::json(200, json!({"data": [{"id": "claude-b"}, {"id": "claude-a"}], "has_more": true, "last_id": "claude-a"})))
        .push(Reply::json(200, json!({"data": [{"id": "claude-c"}], "has_more": false, "last_id": "claude-c"})));
    let ctx = anthropic_ctx(&server, "", "");
    assert_eq!(list_models(&ctx, 200).await.unwrap(), ["claude-a", "claude-b", "claude-c"]);
    let paths: Vec<String> = server.received().into_iter().map(|request| request.path).collect();
    assert_eq!(paths, ["/v1/models", "/v1/models?after_id=claude-a"]);

    let server = FakeLlm::start().await;
    server.push(Reply::json(200, json!({"data": [{"id": "m1"}, {"id": "m2"}, {"id": "m3"}], "has_more": true, "last_id": "m3"})));
    let ctx = anthropic_ctx(&server, "", "");
    assert_eq!(list_models(&ctx, 2).await.unwrap(), ["m1", "m2"]);
    assert_eq!(server.received().len(), 1);
}

// ── Configuration ──────────────────────────────────────────────────────────

fn env_ctx(change: impl FnOnce(&mut Settings)) -> Ctx {
    let mut settings = settings();
    change(&mut settings);
    offline_ctx(settings)
}

#[tokio::test]
async fn provider_configuration_of_the_environment() {
    // OpenAI is the default.
    let ctx = env_ctx(|s| s.openai_api_key = "sk-o".into());
    let config = llm_config(&ctx).await.unwrap();
    assert_eq!((config.provider.as_str(), config.source.as_str()), ("openai", "environment"));
    assert_eq!(default_model(&ctx).await.unwrap(), "gpt-4o-mini");
    ensure_configured(&ctx).await.unwrap();

    let ctx = env_ctx(|s| {
        s.llm_provider = "opencode-go".into();
        s.opencode_api_key = "go-key".into();
    });
    assert_eq!(default_model(&ctx).await.unwrap(), "glm-5.4");
    ensure_configured(&ctx).await.unwrap();

    // openai-compatible needs a base URL and a model.
    let compatible = |base_url: &'static str, model: &'static str| {
        env_ctx(move |s| {
            s.llm_provider = "openai-compatible".into();
            s.llm_api_key = "k".into();
            s.llm_base_url = base_url.into();
            s.default_llm_model = model.into();
        })
    };
    let ctx = compatible("http://localhost:11434/v1", "llama");
    ensure_configured(&ctx).await.unwrap();
    assert_eq!(default_model(&ctx).await.unwrap(), "llama");
    let err = ensure_configured(&compatible("", "llama")).await.unwrap_err();
    assert!(err.to_string().contains("AGENTS_LLM_BASE_URL"), "{err}");
    let err = default_model(&compatible("http://localhost:11434/v1", "")).await.unwrap_err();
    assert!(err.to_string().contains("AGENTS_DEFAULT_LLM_MODEL"), "{err}");

    let ctx = env_ctx(|s| {
        s.llm_provider = "anthropic".into();
        s.anthropic_api_key = "sk-ant".into();
    });
    assert_eq!(default_model(&ctx).await.unwrap(), "claude-opus-5-5");
    ensure_configured(&ctx).await.unwrap();

    // A missing key names its setting, and the call does not go out.
    let ctx = env_ctx(|s| s.llm_provider = "anthropic".into());
    let err = ensure_configured(&ctx).await.unwrap_err();
    assert!(err.to_string().contains("ANTHROPIC_API_KEY"), "{err}");
    let err = chat_completion_json(&ctx, ChatRequest::new("s", "u")).await.unwrap_err();
    assert_eq!(err.to_string(), "ANTHROPIC_API_KEY not configured");

    let ctx = env_ctx(|s| s.llm_provider = "nope".into());
    let err = llm_config(&ctx).await.unwrap_err();
    assert!(err.to_string().contains("Unknown AGENTS_LLM_PROVIDER"), "{err}");
}

#[tokio::test]
async fn environment_keys_and_base_url_reach_the_provider() {
    let server = FakeLlm::start().await;
    server.push(Reply::openai("{}")).push(Reply::anthropic("{}", "end_turn"));
    let base_url = format!("{}/v1", server.url);

    // The generic key wins for the provider of the environment.
    let ctx = env_ctx(|s| {
        s.openai_api_key = "sk-specific".into();
        s.llm_api_key = "sk-generic".into();
        s.llm_base_url = base_url.clone();
        s.default_llm_model = "gpt-env".into();
    });
    chat_completion_json(&ctx, ChatRequest::new("s", "u")).await.unwrap();

    // An override without key uses the key of its provider in the environment.
    let mut claude = llm("anthropic", &server.url, "claude-env");
    claude.api_key = String::new();
    let ctx = env_ctx(|s| s.anthropic_api_key = "sk-ant".into()).with_llm_override(claude);
    chat_completion_json(&ctx, ChatRequest::new("s", "u")).await.unwrap();

    let received = server.received();
    assert_eq!(received[0].header("authorization"), Some("Bearer sk-generic"));
    assert_eq!(received[0].body["model"], "gpt-env");
    assert_eq!(received[1].header("x-api-key"), Some("sk-ant"));

    let catalog = providers_catalog(ctx.settings());
    let ids: Vec<&str> = catalog.iter().map(|provider| provider["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["openai", "anthropic", "opencode-go", "openai-compatible"]);
    let has_key: Vec<bool> = catalog.iter().map(|provider| provider["has_env_key"].as_bool().unwrap()).collect();
    assert_eq!(has_key, [false, true, false, false]);
    assert_eq!(catalog[1]["supports_effort"], true);
    assert_eq!(catalog[3]["needs_base_url"], true);
}

#[tokio::test]
async fn override_changes_only_its_context_and_with_model_keeps_the_rest() {
    let base = env_ctx(|s| s.openai_api_key = "sk-env".into());
    let other = base.with_llm_override(llm("anthropic", "http://x", "claude-x"));
    assert_eq!(llm_config(&other).await.unwrap().provider, "anthropic");
    assert_eq!(llm_config(&other).await.unwrap().source, "override");
    assert_eq!(llm_config(&base).await.unwrap().provider, "openai");

    let agent_ctx = with_model(&other, "claude-agent").await.unwrap();
    let config = llm_config(&agent_ctx).await.unwrap();
    assert_eq!((config.provider.as_str(), config.model.as_str(), config.base_url.as_str()), ("anthropic", "claude-agent", "http://x"));
    assert_eq!(default_model(&agent_ctx).await.unwrap(), "claude-agent");
}

#[tokio::test]
async fn stored_settings_take_over_the_environment() {
    let mut settings = settings();
    settings.llm_settings_from_db = true;
    settings.openai_api_key = "sk-env".into();
    settings.anthropic_api_key = "sk-ant-env".into();
    let Some(schema) = TestSchema::create(settings.clone(), &["llm_settings"]).await else {
        eprintln!("skipped: no database");
        return;
    };
    let ctx = &schema.ctx;

    // Without a stored row the environment applies.
    let config = llm_config(ctx).await.unwrap();
    assert_eq!((config.provider.as_str(), config.source.as_str()), ("openai", "environment"));

    let server = FakeLlm::start().await;
    server.push(Reply::anthropic("{}", "end_turn")).push(Reply::anthropic("{}", "end_turn"));
    let stored_key = secrets::encrypt(ctx.settings(), "sk-stored");
    assert_ne!(stored_key, "sk-stored");
    sqlx::query("INSERT INTO llm_settings (id, provider, api_key, base_url, model, effort) VALUES ($1, 'anthropic', $2, $3, 'claude-db', 'medium')")
        .bind(geoagents_common::models::LLM_SETTINGS_ID)
        .bind(&stored_key)
        .bind(&server.url)
        .execute(ctx.db())
        .await
        .unwrap();

    let config = llm_config(ctx).await.unwrap();
    assert_eq!(config.source, "database");
    assert_eq!((config.provider.as_str(), config.api_key.as_str(), config.model.as_str()), ("anthropic", "sk-stored", "claude-db"));
    chat_completion_json(ctx, ChatRequest::new("s", "u")).await.unwrap();

    // A stored provider without key uses its key of the environment.
    sqlx::query("UPDATE llm_settings SET api_key = ''").execute(ctx.db()).await.unwrap();
    chat_completion_json(ctx, ChatRequest::new("s", "u")).await.unwrap();

    let received = server.received();
    assert_eq!(received[0].header("x-api-key"), Some("sk-stored"));
    assert_eq!(received[0].body["model"], "claude-db");
    assert_eq!(received[0].body["output_config"], json!({"effort": "medium"}));
    assert_eq!(received[1].header("x-api-key"), Some("sk-ant-env"));

    // An override still wins, and the stored settings can be switched off.
    let overridden = ctx.with_llm_override(llm("openai", "", "gpt-x"));
    assert_eq!(llm_config(&overridden).await.unwrap().source, "override");
    settings.llm_settings_from_db = false;
    let Some(off) = TestSchema::create(settings, &["llm_settings"]).await else { return };
    sqlx::query("INSERT INTO llm_settings (id, provider) VALUES ($1, 'anthropic')")
        .bind(geoagents_common::models::LLM_SETTINGS_ID)
        .execute(off.ctx.db())
        .await
        .unwrap();
    assert_eq!(llm_config(&off.ctx).await.unwrap().source, "environment");
    off.drop_schema().await;

    // Deleting the row goes back to the environment.
    sqlx::query("DELETE FROM llm_settings").execute(ctx.db()).await.unwrap();
    assert_eq!(llm_config(ctx).await.unwrap().source, "environment");
    schema.drop_schema().await;
}

#[tokio::test]
async fn a_database_that_does_not_answer_means_no_stored_settings() {
    let ctx = env_ctx(|s| {
        s.llm_settings_from_db = true;
        s.openai_api_key = "sk-env".into();
    });
    let config = llm_config(&ctx).await.unwrap();
    assert_eq!((config.provider.as_str(), config.source.as_str()), ("openai", "environment"));
}
