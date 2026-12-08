//! Planner, synthesizer and evals from end to end against a fake provider,
//! and what reads the database (session history, episode patterns) on tables
//! of a schema of the test.

mod support;

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use geoagents_common::models::{Agent, Run};
use geoagents_common::tools::validate_args;
use geoagents_common::Ctx;
use geoagents_llm::canonical_plans::CANONICAL_PLANNER_EXAMPLES;
use geoagents_llm::evals::{load_suite, run_suite, SuiteOptions};
use geoagents_llm::heuristics::{build_goal_signature, build_planner_heuristics, classify_goal_domain};
use geoagents_llm::plan_validation::validate_plan;
use geoagents_llm::planner::{build_planner_system_prompt, build_session_context, plan_run};
use geoagents_llm::schemas::{plan_schema, synthesis_schema};
use geoagents_llm::synthesizer::{extract_structured_facts_with, synthesize_run, SynthesisInput, SYNTHESIZER_SYSTEM_PROMPT};
use serde_json::{json, Value};
use support::{list, llm, offline_ctx, strings, FakeLlm, Received, Reply, TestSchema, GOLDEN, TOOLS_CATALOG};

fn spatial_tools() -> Vec<String> {
    TOOLS_CATALOG.iter().filter_map(|tool| tool["name"].as_str()).filter(|n| n.starts_with("spatial.")).map(str::to_string).collect()
}

fn run_of(agent: &Agent, payload: &Value) -> Run {
    Run {
        id: 0,
        agent_id: agent.id,
        user_id: None,
        status: "queued".into(),
        input_json: payload.clone(),
        output_json: json!({}),
        error: String::new(),
        started_at: None,
        ended_at: None,
        enqueued_at: None,
        created_at: chrono::Utc::now(),
        step_seq: 0,
        final_text: String::new(),
        session_id: String::new(),
    }
}

/// Context of an agent with the catalog of the golden file, talking to `server`.
fn planner_ctx(server: &FakeLlm, model: &str, allowlist: &[String]) -> (Ctx, Arc<Agent>) {
    let agent = Arc::new(support::agent("flows", "compact", allowlist, &GOLDEN["catalog"]));
    let ctx = offline_ctx(support::settings().expect("settings"))
        .with_agent(agent.clone())
        .with_llm_override(llm("openai", &format!("{}/v1", server.url), model));
    (ctx, agent)
}

fn payload(goal: &str) -> Value {
    json!({"goal": goal, "map_context": {"bbox": GOLDEN["bbox"], "zoom": 17}})
}

// ── Planner ────────────────────────────────────────────────────────────────

#[tokio::test]
async fn plan_run_asks_validates_and_normalizes() {
    let server = FakeLlm::start().await;
    let raw = json!({"steps": [
        {"type": "tool", "name": "spatial.query_layer", "args": {"layer": "tramos", "limit": 5000}},
        {"type": "final"},
    ]});
    server.push(Reply::openai(&raw.to_string()));
    let allowlist = spatial_tools();
    let (ctx, agent) = planner_ctx(&server, "gpt-plan", &allowlist);
    let payload = payload("Lista los tramos que hay en la vista actual.");
    let (ctx, usage) = ctx.collecting_usage();

    let plan = plan_run(&ctx, &run_of(&agent, &payload), &agent, &payload, None).await.unwrap();

    let body = &server.bodies()[0];
    assert_eq!(body["temperature"], json!(0.1));
    assert_eq!(
        body["response_format"],
        json!({"type": "json_schema", "json_schema": {"name": "plan", "schema": plan_schema(&allowlist), "strict": false}})
    );
    assert_eq!(body["messages"][0]["content"], json!(build_planner_system_prompt(&ctx, &agent)));
    let user: Value = serde_json::from_str(body["messages"][1]["content"].as_str().unwrap()).unwrap();
    assert_eq!(user["goal"], payload["goal"]);
    assert_eq!(user["map_context"], payload["map_context"]);
    assert_eq!(user["heuristics"]["pattern_hints"], json!([]));
    assert!(user.get("session_context").is_none() && user.get("execution_context").is_none());

    // What the LLM returned is kept as it came; the step gets an id, the
    // criterion of its tool and the limits of the normalization.
    assert_eq!(plan["_meta"]["raw_plan"], raw);
    assert_eq!(plan["_meta"]["execution_context"], json!({}));
    let steps = list(&plan["steps"]);
    assert_eq!(steps.len(), 2);
    assert_eq!(steps[0]["id"], "s1");
    assert_eq!(steps[0]["success_criteria"], json!({"path": "data.items", "non_empty": true}));
    assert!(steps[0]["args"]["limit"].as_i64().unwrap() < 5000);
    assert_eq!(steps[1]["type"], "final");
    assert_eq!(plan["_meta"]["normalized_plan"]["steps"], plan["steps"]);
    assert!(plan["_meta"]["validated_plan"]["steps"][0].get("success_criteria").is_some());
    assert_eq!(usage.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn plan_run_passes_the_execution_context_and_rejects_bad_plans() {
    let server = FakeLlm::start().await;
    let reply = |steps: Value| Reply::openai(&json!({"steps": steps}).to_string());
    let query = |layer: &str| json!({"type": "tool", "name": "spatial.query_layer", "args": {"layer": layer}});
    server
        .push(reply(json!([query("tramos"), {"type": "final"}])))
        .push(reply(json!([{"type": "tool", "name": "spatial.nearest_neighbor",
                            "args": {"source_layer": "portales", "neighbor_layer": "arquetas"}}, {"type": "final"}])))
        .push(reply(json!([query("farolas"), query("tramos"), {"type": "final"}])))
        .push(Reply::openai(r#"{"steps": "esto no es un plan"}"#))
        .push(Reply::openai("no json at all"));
    let allowlist = vec!["spatial.query_layer".to_string(), "spatial.summary".to_string()];
    let (ctx, agent) = planner_ctx(&server, "gpt-plan-2", &allowlist);
    let payload = payload("Lista los tramos");
    let run = run_of(&agent, &payload);

    let context = json!({"attempt": 2, "failed": [{"id": "s1", "error": "boom"}]});
    let plan = plan_run(&ctx, &run, &agent, &payload, Some(&context)).await.unwrap();
    assert_eq!(plan["_meta"]["execution_context"], context);
    let user: Value = serde_json::from_str(server.bodies()[0]["messages"][1]["content"].as_str().unwrap()).unwrap();
    assert_eq!(user["execution_context"], context);

    let err = plan_run(&ctx, &run, &agent, &payload, None).await.unwrap_err();
    assert_eq!(err.to_string(), "Planner proposed a non-allowed tool at step 0: spatial.nearest_neighbor");

    // A step on a layer that does not exist is dropped by the normalization
    // while another usable one remains.
    let plan = plan_run(&ctx, &run, &agent, &payload, None).await.unwrap();
    let layers: Vec<&Value> = list(&plan["steps"]).iter().filter_map(|step| step.pointer("/args/layer")).collect();
    assert_eq!(layers, [&json!("tramos")]);

    assert!(plan_run(&ctx, &run, &agent, &payload, None).await.is_err());
    assert!(plan_run(&ctx, &run, &agent, &payload, None).await.is_err());
}

#[test]
fn examples_are_valid_lean_plans_over_registered_tools() {
    let registry = support::registry();
    let allowed_keys = ["id", "type", "name", "args", "required", "can_replan", "hypothesis", "success_criteria"];
    for example in CANONICAL_PLANNER_EXAMPLES.iter() {
        let name = &example["name"];
        let steps = list(&example["output"]["steps"]);
        assert_eq!(steps.last(), Some(&json!({"type": "final"})), "{name}");
        for step in &steps[..steps.len() - 1] {
            let tool_name = step["name"].as_str().unwrap();
            let tool = registry.get(tool_name).unwrap_or_else(|| panic!("{name}: {tool_name} is not registered"));
            assert!(step.as_object().unwrap().keys().all(|key| allowed_keys.contains(&key.as_str())), "{name}");
            assert_eq!(validate_args(&tool.input_schema(), &step["args"]), None, "{name}: {tool_name}");
            let properties = tool.input_schema()["properties"].as_object().unwrap().clone();
            assert!(step["args"].as_object().unwrap().keys().all(|arg| properties.contains_key(arg)), "{name}: {tool_name}");
        }
        validate_plan(example["output"].clone()).unwrap_or_else(|err| panic!("{name}: {err}"));
    }
}

#[test]
fn plan_schema_offers_only_what_the_planner_decides() {
    let schema = plan_schema(&["spatial.nearby", "spatial.query_layer", "spatial.nearby"]);
    let tool_step = &schema["properties"]["steps"]["items"]["anyOf"][0];
    let keys: BTreeSet<&str> = tool_step["properties"].as_object().unwrap().keys().map(String::as_str).collect();
    let expected: BTreeSet<&str> =
        ["id", "type", "name", "args", "required", "can_replan", "hypothesis", "success_criteria"].into();
    assert_eq!(keys, expected);
    assert_eq!(tool_step["properties"]["name"]["enum"], json!(["spatial.nearby", "spatial.query_layer"]));
    // Without an allowlist it is not restricted (an empty enum would admit no tool).
    let open = plan_schema::<&str>(&[]);
    assert!(open["properties"]["steps"]["items"]["anyOf"][0]["properties"]["name"].get("enum").is_none());
}

// ── Session history ────────────────────────────────────────────────────────

async fn insert_run(ctx: &Ctx, id: i64, agent_id: i64, session: &str, status: &str, goal: &str, extra: Value) {
    sqlx::query(
        "INSERT INTO runs (id, agent_id, session_id, status, input_json, output_json, error, final_text, created_at) \
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, now() - make_interval(secs => $9))",
    )
    .bind(id)
    .bind(agent_id)
    .bind(session)
    .bind(status)
    .bind(json!({"goal": goal}))
    .bind(extra.get("output").cloned().unwrap_or_else(|| json!({})))
    .bind(extra.get("error").and_then(Value::as_str).unwrap_or(""))
    .bind(extra.get("final_text").and_then(Value::as_str).unwrap_or(""))
    // Higher ids are more recent.
    .bind(1000.0 - id as f64)
    .execute(ctx.db())
    .await
    .unwrap();
}

#[tokio::test]
async fn session_context_condenses_the_previous_runs() {
    let Some(settings) = support::settings() else { return };
    let Some(schema) = TestSchema::create(settings, &["runs"]).await else {
        eprintln!("skipped: no database");
        return;
    };
    let ctx = &schema.ctx;
    let agent = support::agent("session", "compact", &[], &json!([]));
    let mut agent = agent;
    agent.id = 7;
    let mut current = run_of(&agent, &json!({"goal": "ahora"}));
    current.id = 100;

    // Without a session there is no history, and neither with an empty one.
    assert_eq!(build_session_context(ctx, &current).await, None);
    current.session_id = "sess-1".into();
    assert_eq!(build_session_context(ctx, &current).await, None);

    let executed = json!({"executed_outputs": [
        {"type": "tool", "name": "spatial.query_layer", "ok": false},
        {"type": "tool", "name": "spatial.nearby", "ok": true},
        {"type": "final", "name": "final", "ok": true},
    ]});
    insert_run(ctx, 1, 7, "sess-1", "succeeded", "busca elementos cercanos",
               json!({"output": executed, "final_text": format!("Se encontraron 3. {}", "x".repeat(600))})).await;
    insert_run(ctx, 2, 7, "sess-1", "failed", "traza ruta",
               json!({"output": {"executed_outputs": [
                   {"type": "tool", "name": "spatial.network_trace", "ok": false},
                   {"type": "tool", "name": "spatial.route_cost", "ok": false}]},
                      "error": format!("  No path found {}", "e".repeat(300))})).await;
    insert_run(ctx, 3, 7, "sess-1", "failed", "sin detalles", json!({})).await;
    // Not in the history: still running, another session, another agent and the current run.
    insert_run(ctx, 4, 7, "sess-1", "running", "en curso", json!({})).await;
    insert_run(ctx, 5, 7, "sess-2", "succeeded", "otra sesión", json!({})).await;
    insert_run(ctx, 6, 8, "sess-1", "succeeded", "otro agente", json!({})).await;
    insert_run(ctx, 100, 7, "sess-1", "succeeded", "ahora", json!({})).await;

    let history = build_session_context(ctx, &current).await.expect("history");
    assert_eq!(history.len(), 3);
    // Oldest first.
    let first = history[0].as_object().unwrap();
    assert_eq!(first.keys().collect::<Vec<_>>(), ["run_id", "goal", "ok", "final_text", "tools_used"]);
    assert_eq!((&first["run_id"], &first["goal"], &first["ok"]), (&json!(1), &json!("busca elementos cercanos"), &json!(true)));
    assert_eq!(first["tools_used"], json!(["spatial.nearby"]));
    let final_text = first["final_text"].as_str().unwrap();
    assert!(final_text.starts_with("Se encontraron") && final_text.chars().count() == 500);

    let failed = history[1].as_object().unwrap();
    assert_eq!(failed.keys().collect::<Vec<_>>(), ["run_id", "goal", "ok", "tools_tried", "error"]);
    assert_eq!(failed["ok"], false);
    assert_eq!(failed["tools_tried"], json!(["spatial.network_trace", "spatial.route_cost"]));
    let error = failed["error"].as_str().unwrap();
    assert!(error.starts_with("No path found") && error.chars().count() == 200);
    assert_eq!(history[2], json!({"run_id": 3, "goal": "sin detalles", "ok": false}));

    // Another agent with the same session sees nothing of this one.
    let mut other = current.clone();
    other.agent_id = 9;
    assert_eq!(build_session_context(ctx, &other).await, None);

    // At most the last five.
    for id in 10..18 {
        insert_run(ctx, id, 7, "sess-1", "succeeded", &format!("g{id}"), json!({"final_text": "ok"})).await;
    }
    let history = build_session_context(ctx, &current).await.unwrap();
    let ids: Vec<i64> = history.iter().map(|entry| entry["run_id"].as_i64().unwrap()).collect();
    assert_eq!(ids, [13, 14, 15, 16, 17]);

    schema.drop_schema().await;
}

#[tokio::test]
async fn session_context_without_database_is_none() {
    let ctx = offline_ctx(support::settings().expect("settings"));
    let agent = support::agent("offline", "compact", &[], &json!([]));
    let mut run = run_of(&agent, &json!({"goal": "x"}));
    run.session_id = "sess".into();
    assert_eq!(build_session_context(&ctx, &run).await, None);
}

// ── Episode patterns ───────────────────────────────────────────────────────

#[tokio::test]
async fn planner_heuristics_bring_the_patterns_of_past_runs() {
    let Some(settings) = support::settings() else { return };
    let Some(schema) = TestSchema::create(settings, &["episode_patterns"]).await else {
        eprintln!("skipped: no database");
        return;
    };
    let ctx = &schema.ctx;
    let goal = "Traza una ruta de red entre dos puntos";
    let signature = build_goal_signature(goal);
    let domain = classify_goal_domain::<&str>(goal, &[]);
    assert_eq!(domain, "network");

    let insert = |id: i64, signature: String, domain: &'static str, rate: f64, sample: i32| async move {
        sqlx::query(
            "INSERT INTO episode_patterns (id, goal_signature, domain, tool_sequence_signature, tool_sequence, \
             sample_size, success_rate, recommended_strategy) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
        )
        .bind(id)
        .bind(signature)
        .bind(domain)
        .bind(format!("seq{id}"))
        .bind(json!(["spatial.network_trace"]))
        .bind(sample)
        .bind(rate)
        .bind(format!("strategy {id}"))
        .execute(ctx.db())
        .await
        .unwrap();
    };
    insert(1, signature.clone(), "network", 0.5, 4).await;
    insert(2, signature.clone(), "network", 1.0, 2).await;
    insert(3, "other goal".into(), "network", 0.9, 10).await;
    insert(4, "other goal 2".into(), "network", 0.9, 30).await;
    insert(5, "unrelated".into(), "general", 1.0, 99).await;

    let allowlist = vec!["spatial.network_trace".to_string(), "spatial.query_layer".to_string()];
    let agent = support::agent("patterns", "compact", &allowlist, &json!([]));
    let hints = build_planner_heuristics(ctx, &agent, &json!({"goal": goal})).await;

    assert_eq!(
        hints.as_object().unwrap().keys().collect::<Vec<_>>(),
        ["goal_signature", "domain", "initial_tools", "fallback_tools", "pattern_hints"]
    );
    assert_eq!((&hints["goal_signature"], &hints["domain"]), (&json!(signature), &json!("network")));
    assert!(strings(&hints["initial_tools"]).iter().all(|tool| allowlist.contains(tool)));
    // The exact goal first (best rate first), then the best of the domain up to three.
    let strategies = list(&hints["pattern_hints"]).iter().map(|hint| hint["recommended_strategy"].clone()).collect::<Vec<_>>();
    assert_eq!(strategies, [json!("strategy 2"), json!("strategy 1"), json!("strategy 4")]);
    assert_eq!(
        hints["pattern_hints"][0].to_string(),
        format!(r#"{{"goal_signature":{},"tool_sequence":["spatial.network_trace"],"success_rate":1.0,"sample_size":2,"recommended_strategy":"strategy 2"}}"#, json!(signature))
    );
    schema.drop_schema().await;
}

// ── Synthesizer ────────────────────────────────────────────────────────────

fn steps() -> Vec<Value> {
    vec![json!({"type": "tool", "ok": true, "name": "spatial.query_layer", "data": {
        "layer": "tramos", "count_total": 2, "items": [{"id": 1, "name": "a"}, {"id": 2, "name": "b", "geom": "x"}],
    }})]
}

#[tokio::test]
async fn synthesize_run_sends_the_facts_and_returns_the_text() {
    let server = FakeLlm::start().await;
    server
        .push(Reply::openai(r#"{"final_text": "Hay 2 tramos."}"#))
        .push(Reply::anthropic(r#"{"final_text": "Two segments."}"#, "end_turn"))
        .push(Reply::openai(r#"{"final_text": null}"#));
    let mut settings = support::settings().expect("settings");
    settings.response_language = "es".into();
    settings.synthesizer_max_items = 1;
    let base = offline_ctx(settings);
    let plan = json!({"steps": [{"type": "tool", "name": "spatial.query_layer"}, {"type": "final"}]});
    let steps = steps();
    let input = |language: &'static str| SynthesisInput {
        goal: "¿Qué tramos hay?",
        agent_name: "demo",
        agent_profile: "compact",
        plan: &plan,
        step_outputs: &steps,
        session_context: None,
        language,
    };

    let ctx = base.with_llm_override(llm("openai", &format!("{}/v1", server.url), "gpt-synth"));
    assert_eq!(synthesize_run(&ctx, input("")).await.unwrap(), json!({"final_text": "Hay 2 tramos."}));
    let claude = base.with_llm_override(llm("anthropic", &server.url, "claude-synth"));
    assert_eq!(synthesize_run(&claude, input("en")).await.unwrap(), json!({"final_text": "Two segments."}));
    assert_eq!(synthesize_run(&ctx, input("")).await.unwrap(), json!({"final_text": ""}));

    let bodies = server.bodies();
    assert_eq!(bodies[0]["temperature"], json!(0.1));
    assert_eq!(
        bodies[0]["response_format"]["json_schema"],
        json!({"name": "synthesis", "schema": synthesis_schema(), "strict": true})
    );
    assert_eq!(bodies[0]["messages"][0]["content"], SYNTHESIZER_SYSTEM_PROMPT);
    let user: Value = serde_json::from_str(bodies[0]["messages"][1]["content"].as_str().unwrap()).unwrap();
    assert_eq!(user["answer_language"], "Spanish");
    assert_eq!(user["executed_tool_names"], json!(["spatial.query_layer"]));
    assert_eq!(user["plan_tools"], json!([{"type": "tool", "tool": "spatial.query_layer"}]));
    // AGENTS_SYNTHESIZER_MAX_ITEMS of the settings: one item, flagged as incomplete.
    let fact = &user["structured_facts"][0];
    assert_eq!((&fact["listed"], &fact["listed_total"], &fact["list_complete"]), (&json!(1), &json!(2), &json!(false)));

    assert_eq!(bodies[1]["system"][0]["text"], SYNTHESIZER_SYSTEM_PROMPT);
    assert_eq!(bodies[1]["output_config"]["format"], json!({"type": "json_schema", "schema": synthesis_schema()}));
    let user: Value = serde_json::from_str(bodies[1]["messages"][0]["content"].as_str().unwrap()).unwrap();
    assert_eq!(user["answer_language"], "English");
}

#[test]
fn lists_say_whether_they_are_complete() {
    let fact = |items: usize, total: Value, max_items: usize| {
        let items: Vec<Value> = (0..items).map(|i| json!({"id": i, "geom": "POINT(0 0)", "note": null})).collect();
        let step = json!({"type": "tool", "ok": true, "name": "spatial.query_layer",
                          "data": {"layer": "l", "count_total": total, "items": items}});
        extract_structured_facts_with(&[step], max_items).remove(0)
    };
    // A short list is passed in full, without geometries or nulls.
    let short = fact(3, json!(3), 25);
    assert_eq!((&short["listed"], &short["listed_total"], &short["list_complete"]), (&json!(3), &json!(3), &json!(true)));
    assert_eq!(short["items"][0], json!({"id": 0}));
    // A long one is cut and flagged.
    let long = fact(40, json!(40), 25);
    assert_eq!((&long["listed"], &long["listed_total"], &long["list_complete"]), (&json!(25), &json!(40), &json!(false)));
    // The limit of the tool also counts as incomplete.
    let limited = fact(10, json!(500), 25);
    assert_eq!((&limited["listed"], &limited["listed_total"], &limited["list_complete"]), (&json!(10), &json!(500), &json!(false)));
    // A total that makes no sense is replaced by what there is.
    let odd = fact(4, json!(2), 25);
    assert_eq!((&odd["listed_total"], &odd["list_complete"]), (&json!(4), &json!(true)));
    // The size budget cuts before max_items, but never below one item.
    let wide = json!({"type": "tool", "ok": true, "name": "spatial.query_layer", "data": {"layer": "l", "items":
        (0..30).map(|i| json!({"id": i, "a": "a".repeat(190), "b": "b".repeat(190), "c": "c".repeat(190)})).collect::<Vec<_>>()}});
    let wide = extract_structured_facts_with(&[wide], 25).remove(0);
    let listed = wide["listed"].as_i64().unwrap();
    assert!((1..25).contains(&listed), "{listed}");
    assert_eq!(wide["list_complete"], false);
}

// ── Evals ──────────────────────────────────────────────────────────────────

fn suite_path() -> String {
    format!("{}/../../evals/planner_cases.json", env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn bundled_suite_is_valid_and_uses_registered_tools() {
    let suite = load_suite(&suite_path()).unwrap();
    let registry = support::registry();
    let layers = list(&suite["catalog"]).iter().map(|layer| layer["name"].clone()).collect::<Vec<_>>();
    assert!(list(&suite["cases"]).len() >= 10);
    for case in list(&suite["cases"]) {
        let expect = &case["expect"];
        let named = ["tools", "tools_include", "tools_forbid"]
            .iter()
            .flat_map(|key| list(&expect[*key]).iter())
            .chain(list(&expect["args"]).iter().map(|check| &check["tool"]));
        for tool in named {
            assert!(registry.contains(tool.as_str().unwrap()), "{}: {tool}", case["id"]);
        }
        assert!(list(&expect["layers"]).iter().all(|layer| layers.contains(layer)), "{}", case["id"]);
    }
}

#[test]
fn load_suite_rejects_bad_files() {
    let dir = std::env::temp_dir().join(format!("llm-evals-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    let cases = [
        (json!({"cases": []}), "El fichero de casos no tiene 'cases'."),
        (json!({"cases": [{"id": "a"}]}), "Cada caso necesita 'id' y 'goal'."),
        (json!({"cases": [{"id": "a", "goal": "x"}, {"id": "a", "goal": "y"}]}), "Caso repetido: a"),
    ];
    for (i, (content, message)) in cases.iter().enumerate() {
        let path = dir.join(format!("{i}.json"));
        std::fs::write(&path, content.to_string()).unwrap();
        assert_eq!(load_suite(path.to_str().unwrap()).unwrap_err().to_string(), *message);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Fake LLM: answers according to the goal of the case.
fn planner_reply(request: &Received) -> Reply {
    let user: Value = serde_json::from_str(request.body["messages"][1]["content"].as_str().unwrap()).unwrap();
    let goal = user["goal"].as_str().unwrap();
    let plan = if goal.contains("portales") {
        json!({"steps": [
            {"id": "s1", "type": "tool", "name": "spatial.nearby", "required": true,
             "args": {"layer": "portales", "point": {"lon": -3.7035, "lat": 40.417}, "radius_m": 100}},
            {"type": "final"},
        ]})
    } else if goal.contains("roto") {
        json!({"steps": "esto no es un plan"})
    } else {
        json!({"steps": [
            {"id": "s1", "type": "tool", "name": "spatial.query_layer", "required": true,
             "args": {"layer": "tramos", "bbox": {"west": -3.708, "south": 40.414, "east": -3.699, "north": 40.42}}},
            {"type": "final"},
        ]})
    };
    Reply::openai(&plan.to_string())
}

fn suite() -> Value {
    let mut suite = load_suite(&suite_path()).unwrap();
    let map_context = suite["cases"][0]["map_context"].clone();
    suite["cases"] = json!([
        {"id": "ok-nearby", "goal": "portales a 100 m", "map_context": map_context,
         "expect": {"tools": ["spatial.nearby"], "layers": ["portales"],
                    "args": [{"tool": "spatial.nearby", "path": "radius_m", "equals": 100}]}},
        {"id": "wrong-tool", "goal": "lista los tramos", "map_context": map_context,
         "expect": {"tools_include": ["spatial.intersects"]}},
        {"id": "invalid-plan", "goal": "plan roto", "expect": {}},
    ]);
    suite
}

fn evals_ctx(server: &FakeLlm, model: &str) -> Ctx {
    offline_ctx(support::settings().expect("settings")).with_llm_override(llm("openai", &format!("{}/v1", server.url), model))
}

#[tokio::test]
async fn run_suite_scores_real_planner_output_without_touching_the_database() {
    let server = FakeLlm::with(planner_reply).await;
    let ctx = evals_ctx(&server, "gpt-evals");
    let seen: Mutex<Vec<Value>> = Mutex::new(Vec::new());
    let on_result = |result: &Value| seen.lock().unwrap().push(result["id"].clone());

    let options = SuiteOptions { workers: 3, on_result: Some(&on_result), ..SuiteOptions::default() };
    let report = run_suite(&ctx, &suite(), options).await.unwrap();

    // Planned concurrently, reported in the order of the suite.
    let results = list(&report["results"]);
    let ids: Vec<&Value> = results.iter().map(|result| &result["id"]).collect();
    assert_eq!(ids, ["ok-nearby", "wrong-tool", "invalid-plan"]);
    assert_eq!(*seen.lock().unwrap(), ids.into_iter().cloned().collect::<Vec<_>>());

    let ok = &results[0];
    assert_eq!(ok["passed"], true, "{}", ok["failures"]);
    assert_eq!(ok["tools"], json!(["spatial.nearby"]));
    assert_eq!(ok["attempt"], 1);
    assert_eq!(ok["raw_plan"][0]["name"], "spatial.nearby");
    assert_eq!((&ok["usage"]["calls"], &ok["usage"]["prompt_tokens"]), (&json!(1), &json!(120)));
    assert_eq!(
        ok.as_object().unwrap().keys().collect::<Vec<_>>(),
        ["id", "goal", "passed", "failures", "error", "tools", "plan", "raw_plan", "latency_ms", "usage", "attempt"]
    );
    assert_eq!(results[1]["passed"], false);
    assert!(results[1]["failures"][0].as_str().unwrap().contains("spatial.intersects"));
    assert_eq!(results[2]["passed"], false);
    assert!(!results[2]["error"].as_str().unwrap().is_empty());
    assert!(results[2]["failures"][0].as_str().unwrap().starts_with("plan inválido: "));
    assert_eq!((&report["summary"]["passed"], &report["summary"]["errors"]), (&json!(1), &json!(1)));
    assert_eq!(report["summary"]["prompt_tokens"], 360);

    // The prompt carries the catalog and the tools of the suite, with the model of the context.
    let body = &server.bodies()[0];
    assert_eq!(body["model"], "gpt-evals");
    let system_prompt = body["messages"][0]["content"].as_str().unwrap();
    assert!(system_prompt.split("## Layers\n").nth(1).unwrap().contains(r#""name":"portales""#));
    assert!(system_prompt.contains(r#""name":"planner-evals""#));
}

#[tokio::test]
async fn run_suite_only_and_repeat() {
    let server = FakeLlm::with(planner_reply).await;
    let ctx = evals_ctx(&server, "gpt-evals-2");
    let only = vec!["ok-nearby".to_string()];
    let options = SuiteOptions { only: Some(&only), repeat: 3, ..SuiteOptions::default() };
    let report = run_suite(&ctx, &suite(), options).await.unwrap();
    let attempts: Vec<&Value> = list(&report["results"]).iter().map(|result| &result["attempt"]).collect();
    assert_eq!(attempts, [1, 2, 3]);
    assert_eq!(report["summary"]["pass_rate"].to_string(), "1.0");
    assert_eq!(server.received().len(), 3);

    // No case selected: an empty report, not an error.
    let none = vec!["no-existe".to_string()];
    let report = run_suite(&ctx, &suite(), SuiteOptions { only: Some(&none), ..SuiteOptions::default() }).await.unwrap();
    assert_eq!(report["summary"]["cases"], 0);

    // A case can plan with another profile, and a suite can name its tools.
    let mut suite = suite();
    suite["tool_allowlist"] = json!(["spatial.nearby", "spatial.query_layer"]);
    suite["cases"][0]["profile"] = json!("rich");
    let report = run_suite(&ctx, &suite, SuiteOptions { only: Some(&only), ..SuiteOptions::default() }).await.unwrap();
    assert_eq!(report["summary"]["passed"], 1);
    let system_prompt = server.bodies().last().unwrap()["messages"][0]["content"].as_str().unwrap().to_string();
    assert!(system_prompt.contains(r#""profile":"rich""#));
    assert!(system_prompt.contains("### spatial.nearby") && !system_prompt.contains("### spatial.buffer"));
}
