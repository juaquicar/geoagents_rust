//! The Rust port against the outputs of the Python version for the same
//! inputs (fixtures/python_golden.json, written by fixtures/make_golden.py).
//! JSON is compared as the text Python would write, so key order and number
//! formatting count.

mod support;

use std::sync::Arc;

use geoagents_common::models::Run;
use geoagents_llm::canonical_plans::CANONICAL_PLANNER_EXAMPLES;
use geoagents_llm::evals::{score_plan, summarize};
use geoagents_llm::heuristics::{
    build_goal_signature, classify_goal_domain, goal_keywords, infer_analysis_types, infer_layers, normalize_goal,
    recommend_strategy, select_fallback_tools, select_initial_tools, tool_sequence_signature,
};
use geoagents_llm::plan_postprocessor::normalize_plan;
use geoagents_llm::plan_validation::{validate_plan, validate_plan_gis_references};
use geoagents_llm::planner::{
    build_planner_system_prompt, build_planner_user_prompt, render_tools_catalog, tool_planner_note, tool_verify_hint,
};
use geoagents_llm::pyfmt::{
    dumps_compact, dumps_spaced, fixed, float_repr, py_repr, py_str, round_float, thousands,
};
use geoagents_llm::schemas::{plan_schema, synthesis_schema};
use geoagents_llm::synthesizer::{
    answer_language, build_synthesizer_user_prompt, build_tool_facts, build_verification_summary,
    extract_structured_facts_with, SynthesisInput,
};
use serde_json::{json, Value};
use support::{list, strings, GOLDEN, TOOLS_CATALOG};

/// Same JSON text as Python, with a readable diff position on failure.
#[track_caller]
fn assert_same(actual: &Value, expected: &Value, what: &str) {
    let (actual, expected) = (dumps_compact(actual), dumps_compact(expected));
    assert_same_text(&actual, &expected, what);
}

#[track_caller]
fn assert_same_text(actual: &str, expected: &str, what: &str) {
    if actual == expected {
        return;
    }
    let (a, e): (Vec<char>, Vec<char>) = (actual.chars().collect(), expected.chars().collect());
    let at = a.iter().zip(&e).position(|(x, y)| x != y).unwrap_or(a.len().min(e.len()));
    let window = |chars: &[char]| -> String {
        chars[at.saturating_sub(120)..chars.len().min(at + 120)].iter().collect()
    };
    panic!("{what}: differs at char {at}\n  rust:   {}\n  python: {}", window(&a), window(&e));
}

fn text_values(items: &[String]) -> Value {
    json!(items)
}

#[test]
fn number_and_text_formatting() {
    for row in list(&GOLDEN["formatting"]) {
        let x = row["x"].as_f64().unwrap();
        let expect = |key: &str| row[key].as_str().unwrap().to_string();
        assert_eq!(float_repr(x), expect("repr"), "repr of {x:e}");
        assert_eq!(dumps_compact(&json!(x)), expect("json"), "json of {x:e}");
        assert_eq!(fixed(x, 1), expect("f1"), ".1f of {x:e}");
        assert_eq!(fixed(x, 4), expect("f4"), ".4f of {x:e}");
        assert_eq!(fixed(x, 5), expect("f5"), ".5f of {x:e}");
        assert_eq!(thousands(x, 0), expect("c0"), ",.0f of {x:e}");
        assert_eq!(thousands(x, 1), expect("c1"), ",.1f of {x:e}");
        assert_eq!(round_float(x, 6), row["round6"].as_f64().unwrap(), "round 6 of {x:e}");
        assert_eq!(round_float(x, 4), row["round4"].as_f64().unwrap(), "round 4 of {x:e}");
    }
    for row in list(&GOLDEN["python_text"]) {
        let value = &row["value"];
        assert_eq!(py_str(value), row["str"].as_str().unwrap(), "str of {value}");
        assert_eq!(py_repr(value), row["repr"].as_str().unwrap(), "repr of {value}");
        assert_eq!(dumps_compact(value), row["compact"].as_str().unwrap(), "compact json of {value}");
        assert_eq!(dumps_spaced(value), row["spaced"].as_str().unwrap(), "spaced json of {value}");
    }
}

#[test]
fn schemas_examples_and_tool_hints() {
    assert_same(&synthesis_schema(), &GOLDEN["synthesis_schema"], "synthesis schema");
    let schema = plan_schema(&["spatial.nearby", "spatial.query_layer", "spatial.nearby"]);
    assert_same(&schema, &GOLDEN["plan_schema"], "plan schema");
    assert_same(&json!(*CANONICAL_PLANNER_EXAMPLES), &GOLDEN["canonical_examples"], "canonical examples");

    let hints = GOLDEN["tool_verify_hints"].as_object().unwrap();
    let notes = GOLDEN["tool_planner_notes"].as_object().unwrap();
    for tool in TOOLS_CATALOG.iter() {
        let name = tool["name"].as_str().unwrap();
        assert_eq!(tool_verify_hint(name).as_ref(), hints.get(name), "verify hint of {name}");
        assert_eq!(tool_planner_note(name), notes.get(name).and_then(Value::as_str), "note of {name}");
    }
    assert!(hints.keys().chain(notes.keys()).all(|name| TOOLS_CATALOG.iter().any(|tool| tool["name"] == **name)));
}

#[test]
fn tools_catalog_text() {
    assert_same_text(
        &render_tools_catalog(&TOOLS_CATALOG),
        GOLDEN["tools_catalog_text"].as_str().unwrap(),
        "tools catalog",
    );
    // The registry of the tests exports what the Python one does.
    let exported = support::registry().export_catalog(&[]);
    assert_same(&json!(exported), &json!(*TOOLS_CATALOG), "exported catalog");
}

#[tokio::test]
async fn planner_prompts() {
    let Some(settings) = support::settings() else {
        eprintln!("skipped: no settings");
        return;
    };
    let ctx = support::offline_ctx(settings);
    for case in list(&GOLDEN["planner_prompts"]) {
        let mut agent = support::agent(
            case["agent_name"].as_str().unwrap(),
            case["profile"].as_str().unwrap(),
            &strings(&case["allowlist"]),
            &GOLDEN["catalog"],
        );
        agent.system_prompt = case["agent_system_prompt"].as_str().unwrap().to_string();
        let agent = Arc::new(agent);
        let ctx = ctx.with_agent(agent.clone());

        let system_prompt = build_planner_system_prompt(&ctx, &agent);
        assert_same_text(&system_prompt, case["system_prompt"].as_str().unwrap(), "planner system prompt");

        let run = unsaved_run(&case["payload"]);
        let execution_context = Some(&case["execution_context"]).filter(|context| !context.is_null());
        let user_prompt = build_planner_user_prompt(&ctx, &run, &agent, &case["payload"], execution_context).await;
        assert_same_text(&user_prompt, case["user_prompt"].as_str().unwrap(), "planner user prompt");
    }
}

fn unsaved_run(payload: &Value) -> Run {
    Run {
        id: 0,
        agent_id: 0,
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

#[test]
fn plan_validation() {
    for (i, case) in list(&GOLDEN["validate_plan"]).iter().enumerate() {
        match (validate_plan(case["input"].clone()), case.get("error").and_then(Value::as_str)) {
            (Ok(plan), None) => assert_same(&plan, &case["output"], &format!("validated plan {i}")),
            (Err(err), Some(expected)) => assert_eq!(err.to_string(), expected, "error of plan {i}"),
            (Ok(plan), Some(expected)) => panic!("plan {i} should fail with {expected:?}, got {plan}"),
            (Err(err), None) => panic!("plan {i} should be valid: {err}"),
        }
    }
    let catalog = list(&GOLDEN["catalog"]);
    for (i, case) in list(&GOLDEN["gis_references"]).iter().enumerate() {
        let error = validate_plan_gis_references(&case["input"], catalog).err().map(|e| e.to_string());
        assert_eq!(error.unwrap_or_default(), case["error"].as_str().unwrap(), "gis references of plan {i}");
    }
}

#[test]
fn plan_normalization() {
    let catalog = list(&GOLDEN["catalog"]);
    for (i, case) in list(&GOLDEN["normalize_plan"]).iter().enumerate() {
        let plan = normalize_plan(&case["plan"], &case["payload"], case["profile"].as_str().unwrap(), catalog);
        assert_same(&plan, &case["output"], &format!("normalized plan {i} ({})", case["payload"]["goal"]));
    }
}

#[test]
fn synthesizer_facts_and_prompt() {
    let golden = &GOLDEN["synthesizer"];
    let steps = list(&golden["step_outputs"]);
    assert_same(&json!(build_tool_facts(steps)), &golden["tool_facts"], "tool facts");
    assert_same(&json!(extract_structured_facts_with(steps, 25)), &golden["structured_facts"], "structured facts");
    assert_same(
        &json!(extract_structured_facts_with(steps, 4)),
        &golden["structured_facts_max_4"],
        "structured facts with 4 items",
    );
    assert_same(&build_verification_summary(steps), &golden["verification_summary"], "verification summary");

    let input = SynthesisInput {
        goal: "¿Qué hay \"aquí\"?",
        agent_name: "demo",
        agent_profile: "rich",
        plan: &golden["plan"],
        step_outputs: steps,
        session_context: Some(list(&golden["session_context"])),
        language: "es",
    };
    assert_same_text(
        &build_synthesizer_user_prompt(&input, "auto", 25),
        golden["user_prompt"].as_str().unwrap(),
        "synthesizer user prompt",
    );
    let plain = SynthesisInput {
        goal: "g",
        agent_name: "a",
        agent_profile: "compact",
        plan: &json!({"steps": []}),
        step_outputs: &[],
        session_context: None,
        language: "",
    };
    assert_same_text(
        &build_synthesizer_user_prompt(&plain, "auto", 25),
        golden["user_prompt_plain"].as_str().unwrap(),
        "plain synthesizer user prompt",
    );
    for row in list(&golden["languages"]) {
        let (requested, default) = (row[0].as_str().unwrap(), row[1].as_str().unwrap());
        assert_eq!(answer_language(requested, default), row[2].as_str().unwrap(), "{requested:?} / {default:?}");
    }
}

#[test]
fn eval_scoring() {
    let plan = &GOLDEN["score_plan"]["plan"];
    for case in list(&GOLDEN["score_plan"]["cases"]) {
        let failures = score_plan(plan, &case["expect"]);
        assert_same(&text_values(&failures), &case["failures"], &format!("failures of {}", case["expect"]));
    }
    for case in list(&GOLDEN["summarize"]) {
        assert_same(&summarize(list(&case["results"])), &case["summary"], "eval summary");
    }
}

#[test]
fn heuristics() {
    const NONE: &[&str] = &[];
    let allow = ["spatial.network_trace", "spatial.query_layer", "spatial.context_pack"];
    let plan = json!({"steps": [
        {"type": "tool", "name": "spatial.network_trace",
         "args": {"layer": " demo_lines ", "x": {"source_layer": "a"}},
         "success_criteria": {"path": "data.path_found", "equals": true}, "can_replan": true},
        {"type": "final"},
    ]});
    for row in list(&GOLDEN["heuristics"]) {
        let goal = row["goal"].as_str().unwrap();
        let text = |key: &str| row[key].as_str().unwrap();
        let same = |actual: Vec<String>, key: &str| {
            assert_same(&text_values(&actual), &row[key], &format!("{key} of {goal:?}"));
        };
        assert_eq!(normalize_goal(goal), text("normalized"), "{goal:?}");
        same(goal_keywords(goal, 8), "keywords");
        assert_eq!(build_goal_signature(goal), text("signature"), "{goal:?}");
        assert_eq!(classify_goal_domain(goal, NONE), text("domain"), "{goal:?}");
        assert_eq!(classify_goal_domain(goal, &["spatial.count_within"]), text("domain_with_tools"), "{goal:?}");
        same(select_initial_tools(goal, NONE), "initial");
        same(select_initial_tools(goal, &allow), "initial_allow");
        same(select_fallback_tools(goal, None, NONE), "fallback");
        same(select_fallback_tools(goal, Some("spatial.network_trace"), NONE), "fallback_failed");
        same(select_fallback_tools(goal, Some("spatial.nearby"), &allow), "fallback_allow");
        same(
            infer_analysis_types(goal, Some(&plan), &["spatial.network_trace", "spatial.buffer", "utils.ping"]),
            "analysis",
        );
        same(infer_analysis_types(goal, None, NONE), "analysis_plain");
        assert_eq!(recommend_strategy(goal, NONE, None, NONE, NONE), text("strategy"), "{goal:?}");
        assert_eq!(
            recommend_strategy(
                goal,
                &["spatial.query_layer", "spatial.nearby"],
                Some(&json!({"counts": {"refuted": 0}})),
                &[""],
                &allow
            ),
            text("strategy_used"),
            "{goal:?}"
        );
        assert_eq!(
            recommend_strategy(goal, &["spatial.intersects", ""], Some(&json!({"counts": {"refuted": 2}})), NONE, NONE),
            text("strategy_refuted"),
            "{goal:?}"
        );
        assert_eq!(
            recommend_strategy(goal, &["spatial.measure"], Some(&json!({"counts": {}})), &["boom"], &allow),
            text("strategy_error"),
            "{goal:?}"
        );
    }

    let outputs = [
        json!({"resolved_args": {"source_layer": "demo_points", "layer": ""},
               "data": {"target_layer": "demo_polygons", "items": [{"layer": "demo_lines"}, {"layer": 5}]}}),
        json!({"data": null}),
    ];
    assert_same(&text_values(&infer_layers(Some(&plan), &outputs)), &GOLDEN["infer_layers"], "inferred layers");

    for row in list(&GOLDEN["tool_sequence_signatures"]) {
        // Python skips the None of the list; here it cannot be passed.
        assert_eq!(tool_sequence_signature(&strings(&row[0])), row[1].as_str().unwrap());
    }
}
