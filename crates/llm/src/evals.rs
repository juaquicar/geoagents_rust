//! Planner evals. Port of agents_llm/evals.py.
//!
//! Cases with a goal and what is expected of the plan. They measure before
//! and after touching the planner prompt, changing the model or trimming the
//! tool catalog. Each case is planned with the real LLM (`plan_run`) and the
//! resulting plan is scored with deterministic checks; no tool is executed.
//!
//! Format of the cases file (see evals/planner_cases.json):
//!
//! ```json
//! {
//!   "catalog": [ ...layers in the format of Agent.gis_layers_catalog... ],
//!   "tool_allowlist": ["spatial.nearby", ...],
//!   "profile": "compact",
//!   "cases": [
//!     {
//!       "id": "nearby-portales",
//!       "goal": "¿Qué portales hay a 100 m del punto?",
//!       "map_context": {"bbox": {...}, "zoom": 17},
//!       "expect": {
//!         "tools": ["spatial.nearby"],
//!         "tools_include": ["spatial.nearby"],
//!         "tools_forbid": ["spatial.summary"],
//!         "layers": ["portales"],
//!         "max_tool_steps": 2,
//!         "args": [{"tool": "spatial.nearby", "path": "radius_m", "equals": 100}]
//!       }
//!     }
//!   ]
//! }
//! ```
//!
//! `tools` is the exact sequence of tools, `tools_include` must appear in any
//! order and `tools_forbid` must not. In `args`, `path` is a dotted path
//! inside the args of the first call to that tool, and it admits `equals`,
//! `min`, `max` and `exists`. `tool_allowlist` and `profile` are optional.

use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use futures::StreamExt;
use geoagents_common::models::{Agent, Run};
use geoagents_common::util::{elapsed_ms, num, truthy};
use geoagents_common::Ctx;
use serde_json::{json, Value};

use crate::client::summarize_llm_usage;
use crate::planner::plan_run;
use crate::pyfmt::{as_number, py_eq, py_float, py_int, py_repr, py_str, py_str_opt, round_float};

// ── Scoring (deterministic, no LLM) ────────────────────────────────────────

/// The tool steps of a plan.
pub fn plan_tool_steps(plan: &Value) -> Vec<&Value> {
    plan.get("steps")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|step| step.get("type").and_then(Value::as_str) == Some("tool"))
        .collect()
}

fn step_args(step: &Value) -> &Value {
    static EMPTY: Value = Value::Null;
    step.get("args").filter(|args| truthy(args)).unwrap_or(&EMPTY)
}

/// Layer names used in some args: values under keys that contain 'layer'.
fn layers_in(value: &Value, under_layer_key: bool, found: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            for (key, sub) in map {
                layers_in(sub, under_layer_key || key.to_lowercase().contains("layer"), found);
            }
        }
        Value::Array(items) => items.iter().for_each(|sub| layers_in(sub, under_layer_key, found)),
        Value::String(text) if under_layer_key && !text.starts_with("$step:") => {
            if !found.contains(text) {
                found.push(text.clone());
            }
        }
        _ => {}
    }
}

fn layers_used(steps: &[&Value]) -> Vec<String> {
    let mut used = Vec::new();
    for step in steps {
        layers_in(step_args(step), false, &mut used);
    }
    used
}

/// Every scalar value (text or number) that appears in some args, at any level.
fn scalars_in<'a>(value: &'a Value, found: &mut Vec<&'a Value>) {
    match value {
        Value::Object(map) => map.values().for_each(|sub| scalars_in(sub, found)),
        Value::Array(items) => items.iter().for_each(|sub| scalars_in(sub, found)),
        Value::String(_) | Value::Number(_) => found.push(value),
        _ => {}
    }
}

/// Value at a dotted path, or None if it is missing.
fn dig<'a>(mut value: &'a Value, path: &str) -> Option<&'a Value> {
    for part in path.split('.') {
        value = match value {
            Value::Object(map) => map.get(part)?,
            Value::Array(items) if !part.is_empty() && part.chars().all(|c| c.is_ascii_digit()) => {
                items.get(part.parse::<usize>().ok()?)?
            }
            _ => return None,
        };
    }
    Some(value)
}

fn check_arg(steps: &[&Value], check: &Value) -> Option<String> {
    let tool = check.get("tool");
    let path = check.get("path").map(py_str).unwrap_or_default();
    let tool_text = py_str_opt(tool);
    let Some(step) = steps.iter().find(|step| step.get("name") == tool) else {
        return Some(format!("args: no hay ninguna llamada a {tool_text}"));
    };
    let value = dig(step_args(step), &path);
    let label = format!("{tool_text}.{path}");
    if check.get("exists") == Some(&Value::Bool(false)) {
        return value.map(|_| format!("args: {label} no debería estar"));
    }
    let Some(value) = value else {
        return Some(format!("args: falta {label}"));
    };
    if let Some(expected) = check.get("equals") {
        if !py_eq(value, expected) {
            return Some(format!("args: {label} = {}, se esperaba {}", py_repr(value), py_repr(expected)));
        }
    }
    for bound in ["min", "max"] {
        let Some(limit) = check.get(bound) else { continue };
        match (py_float(value), py_float(limit)) {
            (Some(v), Some(b)) => {
                if (bound == "min" && v < b) || (bound == "max" && v > b) {
                    return Some(format!("args: {label} = {} fuera de {bound} {}", py_repr(value), py_repr(limit)));
                }
            }
            _ => return Some(format!("args: {label} = {} no es numérico", py_repr(value))),
        }
    }
    None
}

fn text_list(value: Option<&Value>) -> Vec<&Value> {
    value.and_then(Value::as_array).map(|items| items.iter().collect()).unwrap_or_default()
}

fn repr_list(items: &[&Value]) -> String {
    format!("[{}]", items.iter().map(|item| py_repr(item)).collect::<Vec<_>>().join(", "))
}

/// Failures of the plan against what is expected (empty = it passes).
pub fn score_plan(plan: &Value, expect: &Value) -> Vec<String> {
    let steps = plan_tool_steps(plan);
    let null = Value::Null;
    let tools: Vec<&Value> = steps.iter().map(|step| step.get("name").unwrap_or(&null)).collect();
    let has_tool = |tool: &Value| tools.contains(&tool);
    let mut failures: Vec<String> = Vec::new();

    if let Some(expected) = expect.get("tools") {
        let expected = text_list(Some(expected));
        if tools != expected {
            failures.push(format!("tools: {}, se esperaba {}", repr_list(&tools), repr_list(&expected)));
        }
    }
    let missing: Vec<&Value> = text_list(expect.get("tools_include")).into_iter().filter(|t| !has_tool(t)).collect();
    if !missing.is_empty() {
        failures.push(format!("tools: faltan {} (plan: {})", repr_list(&missing), repr_list(&tools)));
    }
    let forbidden: Vec<&Value> = text_list(expect.get("tools_forbid")).into_iter().filter(|t| has_tool(t)).collect();
    if !forbidden.is_empty() {
        failures.push(format!("tools: no debía usar {}", repr_list(&forbidden)));
    }
    if let Some(max) = expect.get("max_tool_steps") {
        if py_int(max).is_some_and(|max| tools.len() as i64 > max) {
            failures.push(format!("pasos: {} tools, máximo {}", tools.len(), py_str(max)));
        }
    }
    if let Some(min) = expect.get("min_tool_steps") {
        if py_int(min).is_some_and(|min| (tools.len() as i64) < min) {
            failures.push(format!("pasos: {} tools, mínimo {}", tools.len(), py_str(min)));
        }
    }

    let is_used = |used: &[String], layer: &Value| layer.as_str().is_some_and(|name| used.iter().any(|u| u == name));
    if expect.get("layers").is_some_and(truthy) {
        let mut used = layers_used(&steps);
        let missing: Vec<&Value> =
            text_list(expect.get("layers")).into_iter().filter(|layer| !is_used(&used, layer)).collect();
        if !missing.is_empty() {
            used.sort();
            let used: Vec<Value> = used.into_iter().map(Value::String).collect();
            failures.push(format!(
                "capas: faltan {} (usadas: {})",
                repr_list(&missing),
                py_repr(&Value::Array(used))
            ));
        }
    }
    if expect.get("layers_forbid").is_some_and(truthy) {
        let used = layers_used(&steps);
        let wrong: Vec<&Value> =
            text_list(expect.get("layers_forbid")).into_iter().filter(|layer| is_used(&used, layer)).collect();
        if !wrong.is_empty() {
            failures.push(format!("capas: no debía usar {}", repr_list(&wrong)));
        }
    }
    if expect.get("values").is_some_and(truthy) {
        let mut present: Vec<&Value> = Vec::new();
        for step in &steps {
            scalars_in(step_args(step), &mut present);
        }
        let missing: Vec<&Value> = text_list(expect.get("values"))
            .into_iter()
            .filter(|value| !present.iter().any(|p| py_eq(p, value)))
            .collect();
        if !missing.is_empty() {
            failures.push(format!("args: ningún paso usa los valores {}", repr_list(&missing)));
        }
    }

    for check in text_list(expect.get("args")) {
        failures.extend(check_arg(&steps, check));
    }
    failures
}

/// Totals of a list of case results.
pub fn summarize(results: &[Value]) -> Value {
    let total = results.len();
    let passed = results.iter().filter(|r| r.get("passed").is_some_and(truthy)).count();
    let latencies: Vec<i64> =
        results.iter().map(|r| r.get("latency_ms").and_then(as_number).unwrap_or(0.0) as i64).collect();
    let tokens = |key: &str| -> i64 {
        results
            .iter()
            .map(|r| r.get("usage").and_then(|usage| usage.get(key)).and_then(as_number).unwrap_or(0.0) as i64)
            .sum()
    };
    json!({
        "cases": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": num(if total > 0 { round_float(passed as f64 / total as f64, 4) } else { 0.0 }),
        "errors": results.iter().filter(|r| r.get("error").is_some_and(truthy)).count(),
        "latency_ms_avg": if total > 0 { latencies.iter().sum::<i64>() / total as i64 } else { 0 },
        "latency_ms_max": latencies.iter().copied().max().unwrap_or(0),
        "prompt_tokens": tokens("prompt_tokens"),
        "completion_tokens": tokens("completion_tokens"),
        "cached_tokens": tokens("cached_tokens"),
    })
}

// ── Execution ──────────────────────────────────────────────────────────────

/// Checks a suite: it needs cases, each with a distinct `id` and a `goal`.
pub fn check_suite(suite: &Value) -> Result<()> {
    let Some(cases) = suite.get("cases").and_then(Value::as_array).filter(|cases| !cases.is_empty()) else {
        bail!("El fichero de casos no tiene 'cases'.");
    };
    let mut seen: Vec<&Value> = Vec::new();
    for case in cases {
        let (Some(id), Some(_)) =
            (case.get("id").filter(|v| truthy(v)), case.get("goal").filter(|v| truthy(v)))
        else {
            bail!("Cada caso necesita 'id' y 'goal'.");
        };
        if seen.contains(&id) {
            bail!("Caso repetido: {}", py_str(id));
        }
        seen.push(id);
    }
    Ok(())
}

/// Loads and checks a suite file (`evals/planner_cases.json`).
pub fn load_suite(path: &str) -> Result<Value> {
    let text = std::fs::read_to_string(path).with_context(|| format!("cannot read {path}"))?;
    let suite: Value = serde_json::from_str(&text).with_context(|| format!("{path} is not valid JSON"))?;
    check_suite(&suite)?;
    Ok(suite)
}

/// A run that is not saved: what the planner needs to plan a case.
fn unsaved_run(agent: &Agent, payload: &Value) -> Run {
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

/// Plans a case with the LLM and scores it. It runs no tools and saves nothing.
pub async fn run_case(ctx: &Ctx, case: &Value, agent: Arc<Agent>) -> Value {
    let field = |key: &str| case.get(key).cloned().unwrap_or(Value::Null);
    let payload = json!({
        "goal": field("goal"),
        "map_context": case.get("map_context").filter(|v| truthy(v)).cloned().unwrap_or_else(|| json!({})),
    });
    let run = unsaved_run(&agent, &payload);
    let (case_ctx, usage) = ctx.with_agent(agent.clone()).collecting_usage();

    let started = Instant::now();
    let (plan, error) = match plan_run(&case_ctx, &run, &agent, &payload, None).await {
        Ok(plan) => (plan, String::new()),
        Err(err) => (json!({}), format!("{err:#}")),
    };
    let latency_ms = elapsed_ms(started);

    let failures = if error.is_empty() {
        score_plan(&plan, case.get("expect").filter(|v| truthy(v)).unwrap_or(&json!({})))
    } else {
        vec![format!("plan inválido: {error}")]
    };
    let tools: Vec<Value> =
        plan_tool_steps(&plan).iter().map(|step| step.get("name").cloned().unwrap_or(Value::Null)).collect();
    let calls = usage.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).clone();
    json!({
        "id": field("id"),
        "goal": field("goal"),
        "passed": failures.is_empty(),
        "failures": failures,
        "error": error,
        "tools": tools,
        // The final plan and the one the LLM returned before normalizing: if
        // they differ, the failure may be in the normalization and not in the model.
        "plan": plan.get("steps").filter(|v| truthy(v)).cloned().unwrap_or_else(|| json!([])),
        "raw_plan": plan.pointer("/_meta/raw_plan/steps").filter(|v| truthy(v)).cloned().unwrap_or_else(|| json!([])),
        "latency_ms": latency_ms,
        "usage": summarize_llm_usage(&calls),
    })
}

pub struct SuiteOptions<'a> {
    /// Case ids to run (None = all).
    pub only: Option<&'a [String]>,
    pub repeat: usize,
    pub workers: usize,
    /// Called with each case result as it finishes.
    pub on_result: Option<&'a (dyn Fn(&Value) + Send + Sync)>,
}

impl Default for SuiteOptions<'_> {
    fn default() -> Self {
        SuiteOptions { only: None, repeat: 1, workers: 1, on_result: None }
    }
}

/// Temporary agent of a suite. It is not saved in the database.
fn suite_agent(ctx: &Ctx, suite: &Value) -> Agent {
    let text = |key: &str, default: &str| {
        suite.get(key).and_then(Value::as_str).filter(|value| !value.is_empty()).unwrap_or(default).to_string()
    };
    let allowlist = match suite.get("tool_allowlist").filter(|v| truthy(v)) {
        Some(allowlist) => allowlist.clone(),
        None => json!(ctx.app.registry.names()),
    };
    Agent {
        id: 0,
        name: text("agent_name", "planner-evals"),
        owner_id: None,
        system_prompt: text("system_prompt", "Eres un agente espacial analítico."),
        is_active: true,
        profile: text("profile", "compact"),
        llm_model: String::new(),
        created_at: chrono::Utc::now(),
        tool_allowlist: allowlist,
        gis_db_connections: json!([]),
        gis_layers_catalog: suite.get("catalog").filter(|v| v.is_array()).cloned().unwrap_or_else(|| json!([])),
        gis_catalog_updated_at: None,
    }
}

/// Runs the suite against the LLM in force in `ctx` and returns the report
/// `{"summary": {...}, "results": [...]}` (same JSON shape as the Python
/// run_suite). With `workers` > 1 the cases are planned concurrently; the
/// results always come in the order of the suite.
pub async fn run_suite(ctx: &Ctx, suite: &Value, options: SuiteOptions<'_>) -> Result<Value> {
    let agent = Arc::new(suite_agent(ctx, suite));
    let Some(cases) = suite.get("cases").and_then(Value::as_array) else {
        bail!("El fichero de casos no tiene 'cases'.");
    };

    let selected = |case: &&Value| match options.only.filter(|only| !only.is_empty()) {
        Some(only) => case.get("id").and_then(Value::as_str).is_some_and(|id| only.iter().any(|o| o == id)),
        None => true,
    };
    let mut jobs: Vec<(&Value, Arc<Agent>, usize)> = Vec::new();
    for case in cases.iter().filter(selected) {
        let case_agent = match case.get("profile").and_then(Value::as_str).filter(|profile| !profile.is_empty()) {
            Some(profile) if profile != agent.profile => {
                Arc::new(Agent { profile: profile.to_string(), ..(*agent).clone() })
            }
            _ => agent.clone(),
        };
        for attempt in 1..=options.repeat.max(1) {
            jobs.push((case, case_agent.clone(), attempt));
        }
    }

    let mut results: Vec<Value> = Vec::with_capacity(jobs.len());
    // `buffered` keeps the order of the jobs, as the thread pool map of Python.
    let mut stream = futures::stream::iter(jobs)
        .map(|(case, case_agent, attempt)| async move {
            let mut result = run_case(ctx, case, case_agent).await;
            result["attempt"] = json!(attempt);
            result
        })
        .buffered(options.workers.max(1));
    while let Some(result) = stream.next().await {
        if let Some(on_result) = options.on_result {
            on_result(&result);
        }
        results.push(result);
    }
    drop(stream);
    Ok(json!({"summary": summarize(&results), "results": results}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan() -> Value {
        json!({"steps": [
            {"id": "s1", "type": "tool", "name": "spatial.query_layer",
             "args": {"layer": "arquetas", "filters": {"codigo": "AR-0042"}}},
            {"id": "s2", "type": "tool", "name": "spatial.nearby", "depends_on": ["s1"],
             "args": {"layer": "portales", "point": "$step:s1.data.items.0.centroid", "radius_m": 50}},
            {"type": "final"},
        ]})
    }

    #[test]
    fn plan_that_meets_expectations_has_no_failures() {
        let expect = json!({
            "tools": ["spatial.query_layer", "spatial.nearby"],
            "tools_include": ["spatial.nearby"],
            "tools_forbid": ["spatial.summary"],
            "layers": ["arquetas", "portales"],
            "min_tool_steps": 2, "max_tool_steps": 3,
            "args": [
                {"tool": "spatial.nearby", "path": "radius_m", "equals": 50},
                {"tool": "spatial.nearby", "path": "radius_m", "min": 10, "max": 100},
                {"tool": "spatial.query_layer", "path": "filters.codigo", "equals": "AR-0042"},
                {"tool": "spatial.nearby", "path": "limit", "exists": false},
            ],
        });
        assert_eq!(score_plan(&plan(), &expect), Vec::<String>::new());
        assert_eq!(score_plan(&plan(), &json!({})), Vec::<String>::new());
    }

    #[test]
    fn each_kind_of_mismatch_is_reported() {
        let failures = score_plan(
            &plan(),
            &json!({
                "tools": ["spatial.nearby"],
                "tools_include": ["spatial.intersects"],
                "tools_forbid": ["spatial.query_layer"],
                "layers": ["tramos"],
                "max_tool_steps": 1,
                "args": [
                    {"tool": "spatial.nearby", "path": "radius_m", "equals": 100},
                    {"tool": "spatial.nearby", "path": "radius_m", "max": 20},
                    {"tool": "spatial.nearby", "path": "point.lon"},
                    {"tool": "spatial.buffer", "path": "buffer_m"},
                ],
            }),
        );
        assert_eq!(
            failures,
            [
                "tools: ['spatial.query_layer', 'spatial.nearby'], se esperaba ['spatial.nearby']",
                "tools: faltan ['spatial.intersects'] (plan: ['spatial.query_layer', 'spatial.nearby'])",
                "tools: no debía usar ['spatial.query_layer']",
                "pasos: 2 tools, máximo 1",
                "capas: faltan ['tramos'] (usadas: ['arquetas', 'portales'])",
                "args: spatial.nearby.radius_m = 50, se esperaba 100",
                "args: spatial.nearby.radius_m = 50 fuera de max 20",
                "args: falta spatial.nearby.point.lon",
                "args: no hay ninguna llamada a spatial.buffer",
            ]
        );
    }

    #[test]
    fn step_references_do_not_count_as_layers() {
        let plan = json!({"steps": [{"type": "tool", "name": "spatial.buffer",
            "args": {"target_layer": "portales", "source_layer": "$step:s1.data.layer"}}]});
        assert!(score_plan(&plan, &json!({"layers": ["portales"]})).is_empty());
        assert!(!score_plan(&plan, &json!({"layers": ["$step:s1.data.layer"]})).is_empty());
    }

    #[test]
    fn forbidden_layers_and_expected_values() {
        let ok = json!({"layers_forbid": ["tramos"], "values": ["AR-0042", 50]});
        assert!(score_plan(&plan(), &ok).is_empty());
        let failures = score_plan(&plan(), &json!({"layers_forbid": ["arquetas"], "values": ["AR-0042", "cto"]}));
        assert_eq!(
            failures,
            ["capas: no debía usar ['arquetas']", "args: ningún paso usa los valores ['cto']"]
        );
        // A text that is not a number, and a float against an integer.
        let plan = json!({"steps": [{"type": "tool", "name": "t", "args": {"radius_m": 50.0, "name": "x"}}]});
        assert!(score_plan(&plan, &json!({"values": [50]})).is_empty());
        assert_eq!(
            score_plan(&plan, &json!({"args": [{"tool": "t", "path": "name", "min": 1}]})),
            ["args: t.name = 'x' no es numérico"]
        );
    }

    #[test]
    fn summary_of_results() {
        let results = vec![
            json!({"passed": true, "latency_ms": 100, "error": "",
                   "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cached_tokens": 4}}),
            json!({"passed": false, "latency_ms": 300, "error": "x", "usage": {}}),
        ];
        assert_eq!(
            summarize(&results).to_string(),
            r#"{"cases":2,"passed":1,"failed":1,"pass_rate":0.5,"errors":1,"latency_ms_avg":200,"latency_ms_max":300,"prompt_tokens":10,"completion_tokens":2,"cached_tokens":4}"#
        );
        assert_eq!(summarize(&[])["pass_rate"].to_string(), "0.0");
        assert_eq!(summarize(&results[..1])["pass_rate"].to_string(), "1.0");
    }

    #[test]
    fn bad_suites_are_rejected() {
        for suite in [
            json!({"cases": []}),
            json!({"cases": [{"id": "a"}]}),
            json!({"cases": [{"id": "a", "goal": "x"}, {"id": "a", "goal": "y"}]}),
        ] {
            assert!(check_suite(&suite).is_err(), "{suite}");
        }
        assert!(check_suite(&json!({"cases": [{"id": "a", "goal": "x"}]})).is_ok());
        assert!(load_suite("/nonexistent/planner_cases.json").is_err());
    }
}
