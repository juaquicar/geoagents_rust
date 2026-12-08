//! Integration tests of the runner: the execution cycle, its robustness
//! (replans, skipped steps, timeouts, retries), the steps it records and the
//! memory it persists. Planner and synthesizer are fakes; tools are fakes
//! registered under the names the plans use.

mod support;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use geoagents_common::models::{Episode, EpisodePattern, RunMemory};
use geoagents_common::steps::log_step;
use geoagents_common::ToolResult;
use geoagents_core::runner::{execute_run, execute_run_with};
use serde_json::{json, Value};
use support::*;

const QUERY: &str = "spatial.query_layer";

/// `spatial.query_layer` that notes the layer it is asked for and answers
/// with `answer(layer)`.
fn query_tool<F>(calls: &Calls, answer: F) -> FakeTool
where
    F: Fn(&str) -> ToolResult + Send + Sync + 'static,
{
    let calls = calls.clone();
    tool(QUERY, move |args| {
        let layer = layer_of(&args);
        calls.lock().unwrap().push(layer.clone());
        let result = answer(&layer);
        async move { result }
    })
}

fn by_id(output: &Value) -> serde_json::Map<String, Value> {
    output["executed_outputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|step| (step["id"].as_str().unwrap().to_string(), step.clone()))
        .collect()
}

// ── Steps ──────────────────────────────────────────────────────────────────

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parallel_log_step_assigns_unique_idx() {
    with_env(|_| {}, vec![], |env| async move {
        let run = env.goal_run(&[], "objetivo de prueba").await;
        let (tasks_n, per_task) = (8, 10);
        let mut tasks = Vec::new();
        for _ in 0..tasks_n {
            let (pool, run_id) = (env.db().clone(), run.id);
            tasks.push(tokio::spawn(async move {
                for _ in 0..per_task {
                    log_step(&pool, run_id, "tool", "t", json!({}), json!({}), 0, "").await.unwrap();
                }
            }));
        }
        for task in tasks {
            task.await.unwrap();
        }
        let mut idxs: Vec<i32> = env.steps(&run).await.iter().map(|step| step.idx).collect();
        idxs.sort();
        assert_eq!(idxs, (1..=(tasks_n * per_task) as i32).collect::<Vec<_>>());
    })
    .await;
}

#[tokio::test]
async fn full_flow_records_steps_output_and_memory() {
    let tools = vec![fixed_tool(
        "spatial.network_trace",
        json!({"layer": "demo_lines", "path_found": true, "segments": [{"name": "seg-1"}]}),
    )];
    with_env(|_| {}, tools, |env| async move {
        let agent = env.agent(&["spatial.network_trace"], json!({"profile": "investigate"})).await;
        let run = env
            .run(&agent, json!({"goal": "  ejecución completa API  ", "language": "es"}))
            .await;
        let args = json!({
            "layer": "demo_lines",
            "start_point": {"lon": -6.055, "lat": 37.325},
            "end_point": {"lon": -6.056, "lat": 37.326},
        });
        let the_plan = plan(vec![json!({
            "id": "s1", "type": "tool", "name": "spatial.network_trace", "args": args,
            "required": true, "hypothesis": " Hay ruta ",
            "success_criteria": {"path": "data.path_found", "equals": true},
        })]);
        let llm = FakeLlm::new(vec![the_plan.clone()], "síntesis desde API");

        let finished = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();

        assert_eq!(finished.status, "succeeded", "{}", finished.error);
        assert_eq!(finished.error, "");
        assert_eq!(finished.final_text, "síntesis desde API");
        assert!(finished.started_at.is_some() && finished.ended_at.is_some());

        let output = &finished.output_json;
        let mut keys: Vec<&str> = output.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort();
        assert_eq!(
            keys,
            ["executed_outputs", "final_text", "goal", "llm_usage", "map_selection", "ok", "plan",
             "plan_history", "replan_count", "verification_summary"]
        );
        assert_eq!(output["ok"], true);
        assert_eq!(output["goal"], "ejecución completa API");
        assert_eq!(output["plan"], the_plan);
        assert_eq!(output["plan_history"], json!([{"label": "initial", "steps": the_plan["steps"], "_meta": {}}]));
        assert_eq!(output["replan_count"], 0);
        assert_eq!(output["final_text"], "síntesis desde API");
        assert_eq!(output["verification_summary"]["counts"]["verified"], 1);
        assert_eq!(
            output["llm_usage"],
            json!({
                "stages": [
                    {"stage": "plan", "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "latency_ms": 0},
                    {"stage": "synthesize", "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "latency_ms": 0},
                ],
                "total": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "latency_ms": 0},
            })
        );

        let step = &output["executed_outputs"][0];
        let mut step_keys: Vec<&str> = step.as_object().unwrap().keys().map(String::as_str).collect();
        step_keys.sort();
        assert_eq!(
            step_keys,
            ["attempt_count", "attempts", "can_replan", "data", "depends_on", "error", "hypothesis", "id",
             "latency_ms", "latency_ms_total", "name", "ok", "on_fail", "required", "resolved_args",
             "success_criteria", "timeout_s", "type", "verification", "verification_target"]
        );
        assert_eq!(step["id"], "s1");
        assert_eq!(step["type"], "tool");
        assert_eq!(step["name"], "spatial.network_trace");
        assert_eq!(step["required"], true);
        assert_eq!(step["on_fail"], "abort");
        assert_eq!(step["can_replan"], false);
        assert_eq!(step["attempt_count"], 1);
        assert_eq!(step["depends_on"], json!([]));
        assert_eq!(step["resolved_args"], args);
        assert_eq!(step["timeout_s"], 0);
        assert_eq!(step["error"], "");
        assert_eq!(step["data"]["path_found"], true);
        assert_eq!(step["attempts"][0]["attempt"], 1);
        assert_eq!(step["attempts"][0]["ok"], true);
        assert_eq!(step["attempts"][0]["timeout_exceeded"], false);
        assert_eq!(
            step["verification"],
            json!({
                "status": "verified", "target": "Hay ruta", "hypothesis": "Hay ruta",
                "criteria": {"path": "data.path_found", "equals": true}, "observed": true,
                "reason": "Evaluated equals on path 'data.path_found'.",
            })
        );
        let verified = &output["verification_summary"]["verified"][0];
        assert_eq!(verified["id"], "s1");
        assert_eq!(verified["tool"], "spatial.network_trace");
        assert_eq!(verified["attempt_count"], 1);
        assert_eq!(verified["depends_on"], json!([]));
        assert_eq!(verified["resolved_args"], args);
        assert_eq!(verified["reason"], "Evaluated equals on path 'data.path_found'.");

        // The synthesizer gets the goal, the agent and the executed steps.
        let synth = llm.synth_calls.lock().unwrap()[0].clone();
        assert_eq!(synth["goal"], "ejecución completa API");
        assert_eq!(synth["agent_name"], json!(agent.name));
        assert_eq!(synth["agent_profile"], "investigate");
        assert_eq!(synth["language"], "es");
        assert_eq!(synth["step_outputs"], output["executed_outputs"]);

        // Steps: same kinds and names, in the same order, as the Python runner.
        let steps = env.steps(&run).await;
        let names: Vec<String> = steps.iter().map(|s| format!("{}:{}", s.kind, s.name)).collect();
        assert_eq!(
            names,
            ["system:run.start", "llm:llm.plan", "tool:spatial.network_trace", "llm:llm.synthesize",
             "result:planner.result", "system:run.end"]
        );
        assert_eq!(steps.iter().map(|s| s.idx).collect::<Vec<_>>(), [1, 2, 3, 4, 5, 6]);
        assert_eq!(finished.step_seq, 6);
        assert_eq!(steps[0].input_json, json!({"agent_id": agent.id, "user_id": null}));
        assert_eq!(steps[0].output_json, json!({"status": "running"}));
        assert_eq!(steps[1].input_json, json!({"goal": "ejecución completa API", "execution_context": {}}));
        assert_eq!(steps[1].output_json, the_plan);
        assert_eq!(steps[2].input_json, json!({"args": args}));
        assert_eq!(steps[2].output_json["ok"], true);
        assert_eq!(
            steps[3].input_json,
            json!({"goal": "ejecución completa API", "step_outputs": output["executed_outputs"]})
        );
        assert_eq!(steps[3].output_json, json!({"final_text": "síntesis desde API"}));
        assert_eq!(steps[4].input_json, json!({"goal": "ejecución completa API"}));
        assert_eq!(&steps[4].output_json, output);
        assert_eq!(steps[5].output_json, json!({"status": "succeeded"}));

        let memory = RunMemory::for_run(env.db(), run.id).await.unwrap().expect("memory");
        assert_eq!(memory.normalized_goal, "ejecucion completa api");
        assert_eq!(memory.goal_signature, "ejecucion|completa|api");
        assert_eq!(memory.domain, "network");
        assert_eq!(memory.verification_status, "verified");
        assert_eq!(memory.tools_used, json!(["spatial.network_trace"]));
        assert_eq!(memory.tools_search, "spatial.network_trace");
        assert_eq!(memory.tool_sequence_signature, "spatial.network_trace");
        assert_eq!(memory.layers, json!(["demo_lines"]));
        assert_eq!(memory.final_plan, the_plan);
        assert_eq!(memory.errors, json!([]));
        assert_eq!(memory.failure_modes, json!([]));
        assert_eq!(memory.replans, json!([]));
        assert_eq!(memory.outcome["status"], "succeeded");
        assert_eq!(memory.outcome["ok"], true);
        assert_eq!(memory.outcome["final_text"], "síntesis desde API");
        assert_eq!(memory.outcome["tool_steps_executed"], 1);
        assert!(memory.outcome["ended_at"].as_str().unwrap().ends_with("+00:00"));
        assert_eq!(memory.structured_results["successful_tools"], 1);
        assert!(memory.analysis_types.as_array().unwrap().contains(&json!("verification_driven")));

        let episode = Episode::for_run(env.db(), run.id).await.unwrap().expect("episode");
        assert!(episode.success);
        assert_eq!(episode.outcome_status, "succeeded");
        assert_eq!(episode.failure_mode, "");
        assert_eq!(episode.tool_sequence, json!(["spatial.network_trace"]));
        assert!(episode.recommended_strategy.starts_with("Secuencia efectiva detectada: spatial.network_trace."));

        let pattern: EpisodePattern = sqlx::query_as("SELECT * FROM episode_patterns WHERE goal_signature = $1")
            .bind(&memory.goal_signature)
            .fetch_one(env.db())
            .await
            .unwrap();
        assert_eq!((pattern.sample_size, pattern.success_count, pattern.failure_count), (1, 1, 0));
        assert_eq!(pattern.success_rate, 1.0);
        assert_eq!(pattern.last_outcome_status, "succeeded");
        assert_eq!(pattern.tool_sequence, json!(["spatial.network_trace"]));

        // A second run of the same goal and tools joins the same pattern.
        let again = env.run(&agent, json!({"goal": "ejecución completa API"})).await;
        execute_run_with(&env.ctx, again.id, &llm).await.unwrap();
        let (patterns, sample_size): (i64, i64) =
            sqlx::query_as("SELECT count(*), max(sample_size)::bigint FROM episode_patterns")
                .fetch_one(env.db())
                .await
                .unwrap();
        assert_eq!((patterns, sample_size), (1, 2));
    })
    .await;
}

// ── Replans, reuse and skipped steps ───────────────────────────────────────

#[tokio::test]
async fn replan_reuses_identical_successful_steps() {
    let calls = calls();
    let tools = vec![query_tool(&calls, |layer| match layer {
        "no_existe" => ToolResult::err("layer not found"),
        _ => ToolResult::ok(json!({"items": [{"id": 7}], "layer": layer})),
    })];
    with_env(|_| {}, tools, |env| async move {
        let run = env.goal_run(&[QUERY], "objetivo de prueba").await;
        let llm = FakeLlm::new(
            vec![
                plan(vec![
                    tool_step("s1", "portales", json!({})),
                    tool_step("s2", "no_existe", json!({"depends_on": ["s1"], "on_fail": "abort"})),
                ]),
                plan(vec![
                    tool_step("s1", "portales", json!({})),
                    tool_step("s3", "calles", json!({"depends_on": ["s1"]})),
                ]),
            ],
            "ok",
        );

        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();

        assert_eq!(run.status, "succeeded", "{}", run.error);
        assert_eq!(run.output_json["replan_count"], 1);
        // "portales" is queried only once although it is in both plans.
        assert_eq!(seen(&calls), ["portales", "no_existe", "calles"]);

        let outputs = run.output_json["executed_outputs"].as_array().unwrap();
        assert_eq!(outputs.iter().map(|o| o["id"].as_str().unwrap()).collect::<Vec<_>>(), ["s1", "s2", "s1", "s3"]);
        let reused: Vec<&Value> = outputs.iter().filter(|o| o["reused"] == true).collect();
        assert_eq!(reused.len(), 1);
        assert_eq!(reused[0]["id"], "s1");
        assert_eq!(reused[0]["ok"], true);
        assert_eq!(reused[0]["data"]["items"], json!([{"id": 7}]));
        assert_eq!(reused[0]["attempt_count"], 0);

        let steps = env.steps(&run).await;
        let names: Vec<String> = steps.iter().map(|s| format!("{}:{}", s.kind, s.name)).collect();
        assert_eq!(
            names,
            ["system:run.start", "llm:llm.plan", "tool:spatial.query_layer", "tool:spatial.query_layer",
             "llm:llm.replan.request", "llm:llm.replan", "tool:spatial.query_layer",
             "tool:spatial.query_layer", "llm:llm.synthesize", "result:planner.result", "system:run.end"]
        );
        assert_eq!(steps[6].output_json, json!({"ok": true, "reused": true}));
        assert_eq!(steps[6].input_json, json!({"args": {"layer": "portales"}}));
        // Request and answer of the replan carry the same execution context.
        assert_eq!(steps[4].input_json, steps[5].input_json);
        assert_eq!(steps[4].output_json, json!({}));
        let context = &steps[4].input_json["execution_context"];
        assert_eq!(context["replan_count"], 1);
        assert_eq!(context["replan_reason"], "tool_failed");
        assert_eq!(context["last_step"]["id"], "s2");
        assert_eq!(context["executed_steps"].as_array().unwrap().len(), 2);
        assert_eq!(llm.plan_calls.lock().unwrap()[1].as_ref(), Some(context));

        assert_eq!(
            run.output_json["plan_history"].as_array().unwrap().iter().map(|p| p["label"].clone()).collect::<Vec<_>>(),
            [json!("initial"), json!("replan_1")]
        );
        assert_eq!(
            run.output_json["llm_usage"]["stages"].as_array().unwrap().iter().map(|s| s["stage"].clone()).collect::<Vec<_>>(),
            [json!("plan"), json!("replan_1"), json!("synthesize")]
        );
        let memory = RunMemory::for_run(env.db(), run.id).await.unwrap().unwrap();
        assert_eq!(memory.replans.as_array().unwrap().len(), 1);
        assert_eq!(memory.errors, json!(["layer not found"]));
    })
    .await;
}

#[tokio::test]
async fn failed_steps_are_not_reused() {
    let invocations = Arc::new(AtomicUsize::new(0));
    let counter = invocations.clone();
    let tools = vec![tool(QUERY, move |_| {
        let first = counter.fetch_add(1, Ordering::SeqCst) == 0;
        async move { if first { ToolResult::err("boom") } else { ToolResult::ok(json!({"items": []})) } }
    })];
    with_env(|_| {}, tools, |env| async move {
        let run = env.goal_run(&[QUERY], "objetivo de prueba").await;
        let llm = FakeLlm::new(
            vec![
                plan(vec![tool_step("s1", "portales", json!({"on_fail": "abort"}))]),
                plan(vec![tool_step("s1", "portales", json!({"on_fail": "continue"}))]),
            ],
            "ok",
        );
        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();
        assert_eq!(run.status, "succeeded", "{}", run.error);
        assert_eq!(invocations.load(Ordering::SeqCst), 2);
    })
    .await;
}

#[tokio::test]
async fn optional_step_with_unresolvable_reference_is_skipped() {
    let calls = calls();
    let tools = vec![query_tool(&calls, |layer| match layer {
        "portales" => ToolResult::err("sin datos"),
        _ => ToolResult::ok(json!({"n": 1})),
    })];
    with_env(|_| {}, tools, |env| async move {
        let run = env.goal_run(&[QUERY], "objetivo de prueba").await;
        let mut dependent = tool_step("s2", "calles", json!({"required": false, "depends_on": ["s1"]}));
        dependent["args"]["id"] = json!("$step:s1.data.items.0.id");
        let llm = FakeLlm::new(
            vec![plan(vec![
                tool_step("s1", "portales", json!({"required": false, "on_fail": "continue"})),
                dependent,
                tool_step("s3", "parcelas", json!({})),
            ])],
            "ok",
        );

        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();

        assert_eq!(run.status, "succeeded", "{}", run.error);
        let steps = by_id(&run.output_json);
        assert_eq!(steps["s2"]["skipped"], true);
        assert_eq!(steps["s2"]["ok"], false);
        assert_eq!(steps["s2"]["error"], "Step s2: Missing field in reference $step:s1.data.items.0.id: items");
        assert_eq!(steps["s2"]["verification"]["status"], "inconclusive");
        assert_eq!(steps["s3"]["ok"], true);
        // s2 was never invoked.
        assert!(!seen(&calls).contains(&"calles".to_string()));

        let skipped = env.steps(&run).await.into_iter().find(|s| s.output_json["skipped"] == true).unwrap();
        assert_eq!(skipped.output_json, json!({"ok": false, "skipped": true}));
        assert_eq!(skipped.error, steps["s2"]["error"].as_str().unwrap());
    })
    .await;
}

#[tokio::test]
async fn required_step_with_missing_dependency_triggers_replan() {
    let calls = calls();
    let tools = vec![query_tool(&calls, |_| ToolResult::ok(json!({"n": 1})))];
    with_env(|_| {}, tools, |env| async move {
        let run = env.goal_run(&[QUERY], "objetivo de prueba").await;
        let llm = FakeLlm::new(
            vec![
                plan(vec![tool_step("s2", "calles", json!({"depends_on": ["fantasma"]}))]),
                plan(vec![tool_step("s1", "portales", json!({}))]),
            ],
            "ok",
        );
        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();

        assert_eq!(run.status, "succeeded", "{}", run.error);
        assert_eq!(run.output_json["replan_count"], 1);
        assert_eq!(seen(&calls), ["portales"]);
        assert_eq!(
            run.output_json["executed_outputs"][0]["error"],
            "Step s2 depends on unavailable steps: ['fantasma']"
        );
        let memory = RunMemory::for_run(env.db(), run.id).await.unwrap().unwrap();
        assert!(memory.failure_modes.as_array().unwrap().contains(&json!("dependency_resolution")));
    })
    .await;
}

#[tokio::test]
async fn step_referencing_a_step_that_did_not_run_is_skipped() {
    let tools = vec![fixed_tool(QUERY, json!({"n": 1}))];
    with_env(|_| {}, tools, |env| async move {
        let run = env.goal_run(&[QUERY], "objetivo de prueba").await;
        let mut step = tool_step("s1", "calles", json!({"required": false}));
        step["args"]["id"] = json!("$step:s9.data.id");
        let llm = FakeLlm::new(vec![plan(vec![step])], "ok");
        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();
        assert_eq!(run.status, "succeeded", "{}", run.error);
        assert_eq!(
            run.output_json["executed_outputs"][0]["error"],
            "Step s1 references unavailable steps: ['s9']"
        );
    })
    .await;
}

#[tokio::test]
async fn tool_failure_with_abort_policy_triggers_replan() {
    let tools = vec![
        tool(QUERY, |_| async { ToolResult::err("layer not found: unknown_layer") }),
        fixed_tool("spatial.network_trace", json!({"layers": [{"layer": "demo_lines", "count": 5}]})),
    ];
    with_env(|_| {}, tools, |env| async move {
        let run = env.goal_run(&[], "Análisis de red con fallo").await;
        let llm = FakeLlm::new(
            vec![
                // can_replan does not matter: abort + failure replans anyway.
                plan(vec![tool_step("s1", "unknown_layer", json!({"on_fail": "abort", "can_replan": false}))]),
                plan(vec![json!({
                    "id": "s2", "type": "tool", "name": "spatial.network_trace",
                    "args": {"layer": "demo_lines"}, "required": true, "on_fail": "continue",
                })]),
            ],
            "síntesis tras replan",
        );
        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();

        assert_eq!(run.status, "succeeded", "{}", run.error);
        assert_eq!(run.output_json["replan_count"], 1);
        assert_eq!(llm.plan_count(), 2);
        let context = llm.plan_calls.lock().unwrap()[1].clone().expect("execution_context");
        assert_eq!(context["replan_reason"], "tool_failed");
        assert_eq!(
            context["replan_hint"],
            "La tool 'spatial.query_layer' falló con error: layer not found: unknown_layer. \
             Propón una estrategia alternativa: capa diferente, args corregidos, \
             o tool distinta que consiga el mismo objetivo."
        );
        assert_eq!(context["goal"], "Análisis de red con fallo");
        assert_eq!(
            context.as_object().unwrap().keys().collect::<Vec<_>>(),
            ["goal", "map_context", "replan_count", "replan_reason", "replan_hint", "previous_plan_steps",
             "executed_steps", "last_step"]
        );
    })
    .await;
}

#[tokio::test]
async fn abort_policy_without_replans_left_fails_the_run() {
    let tools = vec![tool(QUERY, |_| async { ToolResult::err("layer not found") })];
    with_env(|settings| settings.max_replans = 0, tools, |env| async move {
        let run = env.goal_run(&[QUERY], "objetivo de prueba").await;
        let llm = FakeLlm::new(vec![plan(vec![tool_step("s1", "x", json!({}))])], "ok");
        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();

        assert_eq!(run.status, "failed");
        assert_eq!(run.error, "Tool step failed with abort policy: spatial.query_layer -> layer not found");
        assert!(run.ended_at.is_some());
        assert_eq!(llm.plan_count(), 1);
        assert_eq!(
            env.step_names(&run).await,
            ["system:run.start", "llm:llm.plan", "tool:spatial.query_layer", "error:exception"]
        );
        let last = env.steps(&run).await.pop().unwrap();
        assert_eq!(last.error, run.error);

        let episode = Episode::for_run(env.db(), run.id).await.unwrap().unwrap();
        assert!(!episode.success);
        assert_eq!(episode.outcome_status, "failed");
        assert_eq!(episode.failure_mode, "execution_error");
        assert!(episode.recommended_strategy.starts_with("Evidencia inconclusa o error operativo"));
    })
    .await;
}

#[tokio::test]
async fn tool_failure_with_continue_policy_does_not_replan() {
    let tools = vec![tool(QUERY, |_| async { ToolResult::err("no data") })];
    with_env(|_| {}, tools, |env| async move {
        let run = env.goal_run(&[QUERY], "consulta con fallo no crítico").await;
        let llm = FakeLlm::new(
            vec![plan(vec![tool_step(
                "s1",
                "demo_lines",
                json!({"required": false, "on_fail": "continue", "can_replan": false}),
            )])],
            "síntesis sin replan",
        );
        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();
        assert_eq!(run.status, "succeeded", "{}", run.error);
        assert_eq!(run.output_json["replan_count"], 0);
        assert_eq!(llm.plan_count(), 1);
        let step = &run.output_json["executed_outputs"][0];
        assert_eq!(step["error"], "no data");
        assert_eq!(step["verification"]["reason"], "Tool execution failed before verification: no data");
        assert_eq!(run.output_json["verification_summary"]["counts"]["inconclusive"], 1);
    })
    .await;
}

#[tokio::test]
async fn refuted_hypothesis_replans_and_is_remembered() {
    let trace = json!({
        "layer": "demo_lines", "path_found": false, "reason": "snap_distance_exceeded",
        "segment_ids": [], "total_length_m": 0.0,
    });
    let tools = vec![fixed_tool("spatial.network_trace", trace)];
    with_env(|_| {}, tools, |env| async move {
        let agent = env.agent(&["spatial.network_trace"], json!({})).await;
        let run = env
            .run(
                &agent,
                json!({
                    "goal": "Traza una ruta de red entre dos puntos desconectados",
                    "map_context": {"bbox": {"west": -6.06, "south": 37.32, "east": -6.05, "north": 37.33}, "zoom": 18},
                }),
            )
            .await;
        let step = json!({
            "id": "s1", "type": "tool", "name": "spatial.network_trace",
            "args": {"layer": "demo_lines", "start_point": {"lon": -6.06, "lat": 37.3201},
                     "end_point": {"lon": -6.051, "lat": 37.3299}},
            "required": true, "on_fail": "continue",
            "hypothesis": "Existe una ruta de red válida entre ambos puntos",
            "verification_target": "Comprobar si path_found es true",
            "success_criteria": {"path": "data.path_found", "equals": true},
            "timeout_s": 0, "max_retries": 1, "retry_backoff_s": 0, "can_replan": true, "depends_on": [],
        });
        let llm = FakeLlm::new(vec![plan(vec![step.clone()]), plan(vec![step])], "síntesis refutada");

        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();

        assert_eq!(run.status, "succeeded", "{}", run.error);
        // Initial plan + replan: the hypothesis is refuted in each cycle.
        assert_eq!(run.output_json["verification_summary"]["counts"]["refuted"], 2);
        assert_eq!(run.output_json["replan_count"], 1);
        let context = llm.plan_calls.lock().unwrap()[1].clone().unwrap();
        assert_eq!(context["replan_reason"], "hypothesis_refuted");
        assert_eq!(
            context["replan_hint"],
            "La hipótesis del step 'spatial.network_trace' fue refuted. \
             Propón pasos alternativos que aporten evidencia suficiente para el objetivo."
        );
        assert_eq!(context["map_context"]["zoom"], 18);

        let first = &run.output_json["executed_outputs"][0];
        assert_eq!(first["verification"]["status"], "refuted");
        assert_eq!(first["verification"]["observed"], false);
        assert_eq!(first["verification"]["target"], "Comprobar si path_found es true");
        assert_eq!(first["resolved_args"]["start_point"]["lon"], -6.06);
        // The second cycle asks for the same call: its result is reused.
        assert_eq!(run.output_json["executed_outputs"][1]["reused"], true);

        let memory = RunMemory::for_run(env.db(), run.id).await.unwrap().unwrap();
        assert_eq!(memory.verification_status, "refuted");
        assert_eq!(memory.tools_used, json!(["spatial.network_trace"]));
        assert!(memory.failure_modes.as_array().unwrap().contains(&json!("verification_refuted")));
        assert_eq!(memory.failure_modes_search, "verification_refuted");
        assert_eq!(memory.outcome["replan_count"], 1);
        let episode = Episode::for_run(env.db(), run.id).await.unwrap().unwrap();
        assert_eq!(episode.verification_status, "refuted");
        assert!(!episode.success);
        assert_eq!(episode.failure_mode, "verification_refuted");
        // Initial plan + replan run the same tool: two entries in the sequence.
        assert_eq!(episode.tool_sequence, json!(["spatial.network_trace", "spatial.network_trace"]));
        assert_eq!(episode.replan_count, 1);
        assert!(episode.recommended_strategy.starts_with("Hipótesis refutada"));
    })
    .await;
}

// ── Timeouts and retries ───────────────────────────────────────────────────

#[tokio::test]
async fn statement_timeout_error_is_reported_as_step_timeout() {
    let tools = vec![tool(QUERY, |_| async { ToolResult::err("canceling statement due to statement timeout") })];
    with_env(|_| {}, tools, |env| async move {
        let run = env.goal_run(&[QUERY], "objetivo de prueba").await;
        let llm = FakeLlm::new(
            vec![plan(vec![tool_step(
                "s1",
                "portales",
                json!({"required": false, "on_fail": "continue", "timeout_s": 5}),
            )])],
            "ok",
        );
        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();

        assert_eq!(run.status, "succeeded", "{}", run.error);
        let step = &run.output_json["executed_outputs"][0];
        assert_eq!(step["ok"], false);
        assert_eq!(step["timeout_s"], 5);
        assert_eq!(step["attempts"][0]["timeout_exceeded"], true);
        let error = step["error"].as_str().unwrap();
        assert!(error.starts_with("step timeout exceeded: 0.0") && error.ends_with("s > 5.000s"), "{error}");
        let memory = RunMemory::for_run(env.db(), run.id).await.unwrap().unwrap();
        assert_eq!(memory.failure_modes, json!(["timeout", "verification_inconclusive"]));
    })
    .await;
}

#[tokio::test]
async fn slow_tool_exceeds_its_step_timeout_even_if_it_answers() {
    let tools = vec![tool(QUERY, |_| async {
        tokio::time::sleep(Duration::from_millis(250)).await;
        ToolResult::ok(json!({"n": 1}))
    })];
    with_env(|_| {}, tools, |env| async move {
        let run = env.goal_run(&[QUERY], "objetivo de prueba").await;
        let llm = FakeLlm::new(
            vec![plan(vec![tool_step(
                "s1",
                "portales",
                json!({"required": false, "timeout_s": 0.1, "max_retries": 1}),
            )])],
            "ok",
        );
        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();

        assert_eq!(run.status, "succeeded", "{}", run.error);
        let step = &run.output_json["executed_outputs"][0];
        assert_eq!(step["ok"], false);
        // The timeout is retried like any other failure.
        assert_eq!(step["attempt_count"], 2);
        assert_eq!(step["attempts"][1]["ok"], true);
        assert_eq!(step["attempts"][1]["timeout_exceeded"], true);
        assert!(step["attempts"][1]["elapsed_ms"].as_i64().unwrap() >= 250);
        assert!(step["error"].as_str().unwrap().ends_with("s > 0.100s"), "{}", step["error"]);
        assert_eq!(step["data"], json!({"n": 1}));
    })
    .await;
}

#[tokio::test]
async fn failed_attempts_are_retried_with_backoff() {
    let invocations = Arc::new(AtomicUsize::new(0));
    let counter = invocations.clone();
    let tools = vec![tool(QUERY, move |_| {
        let attempt = counter.fetch_add(1, Ordering::SeqCst);
        async move { if attempt < 2 { ToolResult::err("flaky") } else { ToolResult::ok(json!({"n": 1})) } }
    })];
    with_env(|_| {}, tools, |env| async move {
        let run = env.goal_run(&[QUERY], "objetivo de prueba").await;
        let llm = FakeLlm::new(
            vec![plan(vec![
                tool_step("s1", "portales", json!({"max_retries": 2, "retry_backoff_s": 0.05})),
                // Without retries of its own a step uses AGENTS_STEP_MAX_RETRIES (0).
                tool_step("s2", "calles", json!({"depends_on": ["s1"]})),
            ])],
            "ok",
        );
        let started = std::time::Instant::now();
        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();

        assert_eq!(run.status, "succeeded", "{}", run.error);
        assert!(started.elapsed() >= Duration::from_millis(100));
        let step = &run.output_json["executed_outputs"][0];
        assert_eq!(step["ok"], true);
        assert_eq!(step["error"], "");
        assert_eq!(step["attempt_count"], 3);
        assert_eq!(
            step["attempts"].as_array().unwrap().iter().map(|a| a["error"].clone()).collect::<Vec<_>>(),
            [json!("flaky"), json!("flaky"), json!("")]
        );
        assert_eq!(run.output_json["executed_outputs"][1]["attempt_count"], 1);
        assert_eq!(invocations.load(Ordering::SeqCst), 4);
        // Every attempt is a tool step of the run.
        let tool_steps = env.steps(&run).await.iter().filter(|s| s.kind == "tool").count();
        assert_eq!(tool_steps, 4);
        // Errors of the attempts are remembered even if the step ended well.
        let memory = RunMemory::for_run(env.db(), run.id).await.unwrap().unwrap();
        assert_eq!(memory.errors, json!(["flaky"]));
    })
    .await;
}

// ── Waves ──────────────────────────────────────────────────────────────────

#[tokio::test]
async fn independent_steps_run_concurrently_and_keep_plan_order() {
    // Each call waits for the other one: it only ends if both are running at once.
    let barrier = Arc::new(tokio::sync::Barrier::new(2));
    let answer = |barrier: Arc<tokio::sync::Barrier>, data: Value| async move {
        match tokio::time::timeout(Duration::from_secs(5), barrier.wait()).await {
            Ok(_) => ToolResult::ok(data),
            Err(_) => ToolResult::err("the steps did not run concurrently"),
        }
    };
    let (first, second) = (barrier.clone(), barrier.clone());
    let tools = vec![
        tool(QUERY, move |_| answer(first.clone(), json!({"items": [{"id": 1}], "count_total": 1}))),
        tool("spatial.nearby", move |_| answer(second.clone(), json!({"items": [{"id": 2}]}))),
    ];
    with_env(|_| {}, tools, |env| async move {
        let run = env.goal_run(&[QUERY, "spatial.nearby"], "Consulta dos capas independientes").await;
        let llm = FakeLlm::new(
            vec![plan(vec![
                tool_step("s1", "demo_points", json!({"depends_on": [], "on_fail": "continue"})),
                json!({"id": "s2", "type": "tool", "name": "spatial.nearby",
                       "args": {"layer": "demo_points", "point": {"lon": -6.0, "lat": 37.0}, "radius_m": 50},
                       "required": true, "depends_on": [], "on_fail": "continue"}),
            ])],
            "síntesis paralela",
        );
        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();

        assert_eq!(run.status, "succeeded", "{}", run.error);
        let outputs = run.output_json["executed_outputs"].as_array().unwrap();
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0]["name"], QUERY);
        assert_eq!(outputs[1]["name"], "spatial.nearby");
        assert!(outputs.iter().all(|o| o["ok"] == true), "{outputs:?}");
        // The steps of a wave never share an idx.
        let mut idxs: Vec<i32> = env.steps(&run).await.iter().map(|s| s.idx).collect();
        idxs.dedup();
        assert_eq!(idxs, (1..=7).collect::<Vec<_>>());
    })
    .await;
}

#[tokio::test]
async fn dependent_steps_run_in_order_with_resolved_references() {
    let seen_args = Arc::new(std::sync::Mutex::new(Vec::new()));
    let recorder = seen_args.clone();
    let tools = vec![
        fixed_tool(QUERY, json!({"items": [{"id": 1, "lon": -6.0, "lat": 37.0}], "count_total": 1})),
        tool("spatial.nearby", move |args| {
            recorder.lock().unwrap().push(Value::Object(args));
            async { ToolResult::ok(json!({"items": []})) }
        }),
    ];
    with_env(|_| {}, tools, |env| async move {
        let run = env.goal_run(&[QUERY, "spatial.nearby"], "Primero localiza, luego busca cerca").await;
        let llm = FakeLlm::new(
            vec![plan(vec![
                tool_step("s1", "demo_points", json!({"depends_on": [], "on_fail": "continue"})),
                json!({"id": "s2", "type": "tool", "name": "spatial.nearby",
                       "args": {"layer": "demo_points",
                                "point": {"lon": "$step:s1.data.items.0.lon", "lat": "$step:s1.data.items.0.lat"},
                                "radius_m": 50},
                       "required": true, "depends_on": ["s1"], "on_fail": "continue"}),
            ])],
            "síntesis secuencial",
        );
        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();

        assert_eq!(run.status, "succeeded", "{}", run.error);
        let outputs = run.output_json["executed_outputs"].as_array().unwrap();
        assert_eq!(outputs.iter().map(|o| o["id"].clone()).collect::<Vec<_>>(), [json!("s1"), json!("s2")]);
        let resolved = json!({"layer": "demo_points", "point": {"lon": -6.0, "lat": 37.0}, "radius_m": 50});
        assert_eq!(outputs[1]["resolved_args"], resolved);
        assert_eq!(outputs[1]["depends_on"], json!(["s1"]));
        assert_eq!(seen_args.lock().unwrap().as_slice(), [resolved]);
    })
    .await;
}

#[tokio::test]
async fn map_tools_get_the_view_of_the_user() {
    let seen_args = Arc::new(std::sync::Mutex::new(Vec::new()));
    let recorder = seen_args.clone();
    let tools = vec![tool(QUERY, move |args| {
        recorder.lock().unwrap().push(Value::Object(args));
        async { ToolResult::ok(json!({})) }
    })];
    with_env(|_| {}, tools, |env| async move {
        let agent = env.agent(&[QUERY], json!({})).await;
        let bbox = json!({"west": -6.06, "south": 37.32, "east": -6.05, "north": 37.33});
        let run = env.run(&agent, json!({"goal": "portales", "map_context": {"bbox": bbox, "zoom": 18}})).await;
        let llm = FakeLlm::new(vec![plan(vec![tool_step("s1", "portales", json!({}))])], "ok");
        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();
        assert_eq!(run.status, "succeeded", "{}", run.error);
        // query_layer takes the bbox of the map, but not the zoom.
        assert_eq!(seen_args.lock().unwrap().as_slice(), [json!({"layer": "portales", "bbox": bbox})]);
    })
    .await;
}

// ── Limits and failures ────────────────────────────────────────────────────

#[tokio::test]
async fn plan_with_too_many_tool_steps_fails_the_run() {
    let calls = calls();
    let tools = vec![query_tool(&calls, |_| ToolResult::ok(json!({})))];
    with_env(|settings| settings.max_planner_tool_steps = 2, tools, |env| async move {
        let run = env.goal_run(&[QUERY], "objetivo de prueba").await;
        let steps = (1..=3).map(|i| tool_step(&format!("s{i}"), "portales", json!({}))).collect();
        let llm = FakeLlm::new(vec![plan(steps)], "ok");
        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();
        assert_eq!(run.status, "failed");
        assert_eq!(run.error, "Planner produced too many tool steps: 3 > 2");
        assert!(seen(&calls).is_empty());
        // The plan is rejected before it is recorded.
        assert_eq!(env.step_names(&run).await, ["system:run.start", "error:exception"]);
    })
    .await;
}

#[tokio::test]
async fn planner_error_fails_the_run_and_is_remembered() {
    with_env(|_| {}, vec![], |env| async move {
        let run = env.goal_run(&[], "objetivo de prueba").await;
        let llm = FakeLlm { plan_error: Some("LLM no disponible".into()), ..FakeLlm::new(vec![], "") };
        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();
        assert_eq!(run.status, "failed");
        assert_eq!(run.error, "LLM no disponible");
        assert_eq!(run.output_json, json!({}));
        let memory = RunMemory::for_run(env.db(), run.id).await.unwrap().unwrap();
        assert_eq!(memory.errors, json!(["LLM no disponible"]));
        assert_eq!(memory.failure_modes, json!(["execution_error"]));
        assert_eq!(memory.outcome["ok"], false);
        assert_eq!(memory.tool_sequence_signature, "none");
    })
    .await;
}

#[tokio::test]
async fn tool_outside_the_allowlist_fails_the_run() {
    let calls = calls();
    let tools = vec![query_tool(&calls, |_| ToolResult::ok(json!({})))];
    with_env(|_| {}, tools, |env| async move {
        let run = env.goal_run(&["utils.ping"], "objetivo de prueba").await;
        let llm = FakeLlm::new(vec![plan(vec![tool_step("s1", "portales", json!({}))])], "ok");
        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();
        assert_eq!(run.status, "failed");
        assert_eq!(run.error, "tool not allowed: spatial.query_layer");
        assert!(seen(&calls).is_empty());
        let memory = RunMemory::for_run(env.db(), run.id).await.unwrap().unwrap();
        assert_eq!(memory.failure_modes, json!(["tool_not_allowed"]));
    })
    .await;
}

#[tokio::test]
async fn missing_run_is_an_error() {
    with_env(|_| {}, vec![], |env| async move {
        let err = execute_run_with(&env.ctx, -1, &FakeLlm::default()).await.unwrap_err();
        assert_eq!(err.to_string(), "Run -1 does not exist");
    })
    .await;
}

// ── Direct tool call and echo ──────────────────────────────────────────────

#[tokio::test]
async fn direct_tool_call_persists_memory_and_episode() {
    with_env(|_| {}, vec![], |env| async move {
        let agent = env.agent(&["utils.ping"], json!({})).await;
        let tool_call = json!({"name": "utils.ping", "args": {"message": "hola"}});
        let run = env.run(&agent, json!({"goal": "ping directo", "tool_call": tool_call})).await;

        // No LLM takes part in a direct tool call.
        let run = execute_run(&env.ctx, run.id).await.unwrap();

        assert_eq!(run.status, "succeeded", "{}", run.error);
        assert_eq!(run.final_text, "");
        assert_eq!(
            run.output_json,
            json!({
                "ok": true, "tool": "utils.ping", "data": {"pong": "hola"}, "error": "",
                "verification_summary": {
                    "verified": [], "refuted": [], "inconclusive": [], "not_evaluated": [],
                    "counts": {"verified": 0, "refuted": 0, "inconclusive": 0, "not_evaluated": 0},
                },
            })
        );
        let steps = env.steps(&run).await;
        let names: Vec<String> = steps.iter().map(|s| format!("{}:{}", s.kind, s.name)).collect();
        assert_eq!(names, ["system:run.start", "tool:utils.ping", "result:tool.result", "system:run.end"]);
        assert_eq!(steps[2].input_json, json!({"tool_call": tool_call}));
        assert_eq!(steps[2].output_json, run.output_json);

        // Memory and episode exist, without verification data.
        let memory = RunMemory::for_run(env.db(), run.id).await.unwrap().unwrap();
        assert_eq!(memory.verification_status, "not_evaluated");
        assert_eq!(memory.goal_signature, "ping|directo");
        let episode = Episode::for_run(env.db(), run.id).await.unwrap().unwrap();
        assert_eq!(episode.verification_status, "not_evaluated");
        assert!(episode.success);
        assert_eq!(episode.tool_sequence, json!([]));
    })
    .await;
}

#[tokio::test]
async fn direct_tool_call_failures() {
    with_env(|_| {}, vec![], |env| async move {
        let agent = env.agent(&["utils.ping"], json!({})).await;

        // The tool answers with an error: the run fails with it.
        let run = env.run(&agent, json!({"tool_call": {"name": "utils.ping", "args": {}}})).await;
        let run = execute_run(&env.ctx, run.id).await.unwrap();
        assert_eq!(run.status, "failed");
        assert_eq!(run.error, "missing required field: message");
        assert_eq!(run.output_json["ok"], false);
        assert_eq!(
            env.step_names(&run).await,
            ["system:run.start", "tool:utils.ping", "result:tool.result", "system:run.end"]
        );
        assert_eq!(env.steps(&run).await[3].output_json, json!({"status": "failed"}));

        let run = env.run(&agent, json!({"tool_call": {"name": "utils.now"}})).await;
        let run = execute_run(&env.ctx, run.id).await.unwrap();
        assert_eq!((run.status.as_str(), run.error.as_str()), ("failed", "tool not allowed: utils.now"));
        assert_eq!(env.step_names(&run).await, ["system:run.start", "error:exception"]);

        let run = env.run(&agent, json!({"tool_call": {"name": "  ", "args": {}}})).await;
        let run = execute_run(&env.ctx, run.id).await.unwrap();
        assert_eq!((run.status.as_str(), run.error.as_str()), ("failed", "tool_call.name is required"));

        let open = env.agent(&[], json!({})).await;
        let run = env.run(&open, json!({"tool_call": {"name": "no.such_tool"}})).await;
        let run = execute_run(&env.ctx, run.id).await.unwrap();
        assert_eq!((run.status.as_str(), run.error.as_str()), ("failed", "Tool not found: no.such_tool"));
    })
    .await;
}

#[tokio::test]
async fn run_without_goal_echoes_its_input() {
    with_env(|_| {}, vec![], |env| async move {
        let agent = env.agent(&[], json!({})).await;
        let run = env.run(&agent, json!({"hola": 1})).await;
        let run = execute_run(&env.ctx, run.id).await.unwrap();
        assert_eq!(run.status, "succeeded", "{}", run.error);
        assert_eq!(run.output_json["ok"], true);
        assert_eq!(run.output_json["echo"], json!({"hola": 1}));
        assert_eq!(run.output_json["agent_name"], json!(agent.name));
        assert_eq!(run.output_json["verification_summary"]["counts"]["verified"], 0);
        assert_eq!(env.step_names(&run).await, ["system:run.start", "result:mock.result", "system:run.end"]);
        let memory = RunMemory::for_run(env.db(), run.id).await.unwrap().unwrap();
        assert_eq!(memory.goal_signature, "generic");
        assert_eq!(memory.domain, "generic_spatial");
    })
    .await;
}

// ── LLM usage and model ────────────────────────────────────────────────────

#[tokio::test]
async fn run_output_reports_llm_usage_per_stage() {
    with_env(|_| {}, vec![], |env| async move {
        let run = env.goal_run(&[QUERY], "contar").await;
        let usage = |prompt: i64, completion: i64, cached: i64, latency: i64| {
            Some(json!({"model": "m", "prompt_tokens": prompt, "completion_tokens": completion,
                        "cached_tokens": cached, "latency_ms": latency}))
        };
        let llm = FakeLlm {
            plan_usage: usage(1200, 80, 1024, 40),
            synth_usage: usage(300, 50, 0, 25),
            ..FakeLlm::new(vec![plan(vec![])], "hecho")
        };
        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();

        assert_eq!(run.status, "succeeded", "{}", run.error);
        let usage = &run.output_json["llm_usage"];
        assert_eq!(
            usage["stages"],
            json!([
                {"stage": "plan", "calls": 1, "prompt_tokens": 1200, "completion_tokens": 80, "cached_tokens": 1024, "latency_ms": 40},
                {"stage": "synthesize", "calls": 1, "prompt_tokens": 300, "completion_tokens": 50, "cached_tokens": 0, "latency_ms": 25},
            ])
        );
        assert_eq!(
            usage["total"],
            json!({"calls": 2, "prompt_tokens": 1500, "completion_tokens": 130, "cached_tokens": 1024, "latency_ms": 65})
        );
        let steps = env.steps(&run).await;
        assert_eq!(steps.iter().find(|s| s.name == "llm.plan").unwrap().latency_ms, 40);
        assert_eq!(steps.iter().find(|s| s.name == "llm.synthesize").unwrap().latency_ms, 25);
    })
    .await;
}

#[tokio::test]
async fn an_agent_runs_with_its_own_model() {
    with_env(|_| {}, vec![], |env| async move {
        let llm = FakeLlm::new(vec![plan(vec![])], "ok");
        for model in ["", " gpt-agent "] {
            let agent = env.agent(&[], json!({"llm_model": model})).await;
            let run = env.run(&agent, json!({"goal": "contar"})).await;
            let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();
            assert_eq!(run.status, "succeeded", "{}", run.error);
        }
        // Only the agent with a model of its own changes the configuration.
        assert_eq!(llm.models.lock().unwrap().as_slice(), ["gpt-agent"]);
    })
    .await;
}

/// Planner that only notes the model in force; `with_model` is the real one.
struct ModelProbe(std::sync::Mutex<Vec<String>>);

#[async_trait::async_trait]
impl geoagents_core::runner::RunLlm for ModelProbe {
    async fn plan_run(
        &self,
        ctx: &geoagents_common::Ctx,
        _run: &geoagents_common::models::Run,
        _agent: &geoagents_common::models::Agent,
        _payload: &Value,
        _execution_context: Option<&Value>,
    ) -> anyhow::Result<Value> {
        let model = geoagents_llm::client::default_model(ctx).await?;
        self.0.lock().unwrap().push(model);
        Ok(plan(vec![]))
    }

    async fn build_session_context(
        &self,
        _ctx: &geoagents_common::Ctx,
        _run: &geoagents_common::models::Run,
    ) -> Option<Vec<Value>> {
        None
    }

    async fn synthesize_run(
        &self,
        ctx: &geoagents_common::Ctx,
        _input: geoagents_llm::synthesizer::SynthesisInput<'_>,
    ) -> anyhow::Result<Value> {
        let model = geoagents_llm::client::default_model(ctx).await?;
        self.0.lock().unwrap().push(model);
        Ok(json!({"final_text": "ok"}))
    }
}

#[tokio::test]
async fn the_model_of_the_agent_reaches_planner_and_synthesizer() {
    let configure = |settings: &mut geoagents_common::Settings| {
        settings.llm_provider = "openai".into();
        settings.default_llm_model = "gpt-env".into();
    };
    with_env(configure, vec![], |env| async move {
        let probe = ModelProbe(Default::default());
        for model in ["", "gpt-agent"] {
            let agent = env.agent(&[], json!({"llm_model": model})).await;
            let run = env.run(&agent, json!({"goal": "contar"})).await;
            let run = execute_run_with(&env.ctx, run.id, &probe).await.unwrap();
            assert_eq!(run.status, "succeeded", "{}", run.error);
        }
        assert_eq!(probe.0.lock().unwrap().as_slice(), ["gpt-env", "gpt-env", "gpt-agent", "gpt-agent"]);
        // The global configuration is not touched.
        assert_eq!(geoagents_llm::client::default_model(&env.ctx).await.unwrap(), "gpt-env");
    })
    .await;
}
