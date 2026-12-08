//! Runner: the execution cycle of a run. Port of agents_core/runner.py.
//!
//! plan → execute the tool steps in parallel waves → verify the success
//! criteria → optional replan → synthesize → persist memory. Every phase is
//! recorded as a `RunStep`.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use futures::future::BoxFuture;
use futures::{FutureExt, StreamExt};
use geoagents_common::models::{Agent, Run};
use geoagents_common::steps::log_step;
use geoagents_common::tools::invoke_tool;
use geoagents_common::util::{as_f64, as_i64, to_sorted_json, truthy};
use geoagents_common::Ctx;
use geoagents_llm::client::summarize_llm_usage;
use geoagents_llm::synthesizer::SynthesisInput;
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{json, Map, Value};

use crate::map_selection::build_map_selection;
use crate::memory::persist_run_intelligence;

/// Steps of a wave that run at the same time.
const MAX_PARALLEL_STEPS: usize = 4;

static NULL: Value = Value::Null;

static STEP_REF_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\$step:([a-zA-Z0-9_\-]+)\.").unwrap());
static DEADLINE_ERROR_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"statement timeout|step timeout exceeded").unwrap());

// ── LLM seam ───────────────────────────────────────────────────────────────

/// What the runner needs from the LLM side. The default implementation is
/// [`DefaultLlm`] (the `geoagents_llm` crate); tests inject fakes through
/// [`execute_run_with`].
#[async_trait]
pub trait RunLlm: Send + Sync {
    /// Context that uses the model of the agent for this execution.
    async fn with_model(&self, ctx: &Ctx, model: &str) -> Result<Ctx> {
        geoagents_llm::client::with_model(ctx, model).await
    }

    /// Asks for a plan: `{"steps": [...], "_meta": {...}}`.
    async fn plan_run(
        &self,
        ctx: &Ctx,
        run: &Run,
        agent: &Agent,
        payload: &Value,
        execution_context: Option<&Value>,
    ) -> Result<Value>;

    /// Condensed history of the previous runs of the session.
    async fn build_session_context(&self, ctx: &Ctx, run: &Run) -> Option<Vec<Value>>;

    /// Writes the final answer: `{"final_text": "..."}`.
    async fn synthesize_run(&self, ctx: &Ctx, input: SynthesisInput<'_>) -> Result<Value>;
}

/// The real planner and synthesizer.
pub struct DefaultLlm;

#[async_trait]
impl RunLlm for DefaultLlm {
    async fn plan_run(
        &self,
        ctx: &Ctx,
        run: &Run,
        agent: &Agent,
        payload: &Value,
        execution_context: Option<&Value>,
    ) -> Result<Value> {
        geoagents_llm::planner::plan_run(ctx, run, agent, payload, execution_context).await
    }

    async fn build_session_context(&self, ctx: &Ctx, run: &Run) -> Option<Vec<Value>> {
        geoagents_llm::planner::build_session_context(ctx, run).await
    }

    async fn synthesize_run(&self, ctx: &Ctx, input: SynthesisInput<'_>) -> Result<Value> {
        geoagents_llm::synthesizer::synthesize_run(ctx, input).await
    }
}

// ── Python-semantics helpers ───────────────────────────────────────────────

fn get<'a>(value: &'a Value, key: &str) -> &'a Value {
    value.get(key).unwrap_or(&NULL)
}

/// `value or {}` / `value or []`: a falsy value becomes the given default.
fn or_default(value: &Value, default: Value) -> Value {
    if truthy(value) {
        value.clone()
    } else {
        default
    }
}

/// `(value or "").strip()`.
fn text(value: &Value) -> String {
    match value {
        Value::String(s) => s.trim().to_string(),
        other if truthy(other) => other.to_string(),
        _ => String::new(),
    }
}

/// `str(value)` as an f-string would print it.
pub(crate) fn py_str(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// `repr()` of a list of ids, as it appears in the error texts: `['s1', 's2']`.
fn py_list_repr(items: &[Value]) -> String {
    let parts: Vec<String> = items
        .iter()
        .map(|item| match item {
            Value::String(s) => format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'")),
            other => py_str(other),
        })
        .collect();
    format!("[{}]", parts.join(", "))
}

fn py_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Numbers and booleans (a bool is an int in Python).
fn py_num(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

/// `a == b` in Python: `1 == 1.0`, `True == 1`.
fn py_eq(a: &Value, b: &Value) -> bool {
    if let (Some(x), Some(y)) = (py_num(a), py_num(b)) {
        return x == y;
    }
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(l, r)| py_eq(l, r))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, l)| y.get(k).is_some_and(|r| py_eq(l, r)))
        }
        _ => false,
    }
}

/// Ordering of two values, or the `TypeError` text Python raises.
fn py_cmp(a: &Value, b: &Value, op: &str) -> Result<Ordering, String> {
    if let (Some(x), Some(y)) = (py_num(a), py_num(b)) {
        return Ok(x.partial_cmp(&y).unwrap_or(Ordering::Equal));
    }
    match (a, b) {
        (Value::String(x), Value::String(y)) => Ok(x.cmp(y)),
        (Value::Array(x), Value::Array(y)) => {
            for (l, r) in x.iter().zip(y) {
                if !py_eq(l, r) {
                    return py_cmp(l, r, op);
                }
            }
            Ok(x.len().cmp(&y.len()))
        }
        _ => Err(format!(
            "'{op}' not supported between instances of '{}' and '{}'",
            py_type(a),
            py_type(b)
        )),
    }
}

/// `observed in options`.
fn py_in(observed: &Value, options: &Value) -> Result<bool, String> {
    match options {
        Value::Array(items) => Ok(items.iter().any(|item| py_eq(item, observed))),
        Value::String(haystack) => match observed {
            Value::String(needle) => Ok(haystack.contains(needle.as_str())),
            other => Err(format!(
                "'in <string>' requires string as left operand, not {}",
                py_type(other)
            )),
        },
        Value::Object(map) => match observed {
            Value::String(key) => Ok(map.contains_key(key)),
            Value::Array(_) | Value::Object(_) => {
                Err(format!("unhashable type: '{}'", py_type(observed)))
            }
            _ => Ok(false),
        },
        other => Err(format!("argument of type '{}' is not iterable", py_type(other))),
    }
}

fn parse_index(token: &str) -> Option<i64> {
    token.trim().parse().ok()
}

// ── Step references ────────────────────────────────────────────────────────

fn ensure_tool_allowed(agent: &Agent, tool_name: &str) -> Result<()> {
    let allowlist = agent.allowlist();
    if !allowlist.is_empty() && !allowlist.iter().any(|name| name == tool_name) {
        bail!("tool not allowed: {tool_name}");
    }
    Ok(())
}

/// Completes the arguments of the map tools with the view of the user.
fn enrich_tool_args_from_payload(tool_name: &str, args: &Value, payload: &Value) -> Map<String, Value> {
    let mut args = args.as_object().cloned().unwrap_or_default();
    let map_context = get(payload, "map_context");

    if matches!(
        tool_name,
        "spatial.summary" | "spatial.context_pack" | "spatial.query_layer" | "spatial.intersects"
    ) && !args.contains_key("bbox")
        && truthy(get(map_context, "bbox"))
    {
        args.insert("bbox".into(), get(map_context, "bbox").clone());
    }

    if matches!(tool_name, "spatial.summary" | "spatial.context_pack")
        && !args.contains_key("zoom")
        && !get(map_context, "zoom").is_null()
    {
        args.insert("zoom".into(), get(map_context, "zoom").clone());
    }

    args
}

/// Ids of the steps referenced as `$step:<id>.<path>` anywhere in a value.
pub fn extract_step_references(value: &Value) -> Vec<String> {
    match value {
        Value::String(s) => STEP_REF_RE.captures_iter(s).map(|c| c[1].to_string()).collect(),
        Value::Array(items) => items.iter().flat_map(extract_step_references).collect(),
        Value::Object(map) => map.values().flat_map(extract_step_references).collect(),
        _ => Vec::new(),
    }
}

/// Replaces every `$step:<id>.<path>` string by the value it points to in
/// the results of the executed steps.
pub fn resolve_step_references(
    value: &Value,
    executed_by_id: &HashMap<String, &Value>,
) -> Result<Value, String> {
    match value {
        Value::String(s) => {
            let Some(path) = s.strip_prefix("$step:") else {
                return Ok(value.clone());
            };
            let Some((step_id, rest)) = path.split_once('.') else {
                return Err(format!("Invalid step reference: {s}"));
            };
            let Some(mut cursor) = executed_by_id.get(step_id).copied() else {
                return Err(format!("Reference to unavailable step id: {step_id}"));
            };
            for token in rest.split('.').filter(|t| !t.is_empty()) {
                cursor = match cursor {
                    Value::Array(items) => {
                        let idx = parse_index(token)
                            .ok_or_else(|| format!("Invalid list index in reference {s}: {token}"))?;
                        if idx < 0 || idx as usize >= items.len() {
                            return Err(format!("List index out of bounds in reference {s}: {token}"));
                        }
                        &items[idx as usize]
                    }
                    Value::Object(map) => map
                        .get(token)
                        .ok_or_else(|| format!("Missing field in reference {s}: {token}"))?,
                    _ => return Err(format!("Cannot traverse token '{token}' in reference {s}")),
                };
            }
            Ok(cursor.clone())
        }
        Value::Array(items) => items
            .iter()
            .map(|item| resolve_step_references(item, executed_by_id))
            .collect::<Result<Vec<_>, _>>()
            .map(Value::Array),
        Value::Object(map) => {
            let mut out = Map::new();
            for (key, item) in map {
                out.insert(key.clone(), resolve_step_references(item, executed_by_id)?);
            }
            Ok(Value::Object(out))
        }
        other => Ok(other.clone()),
    }
}

fn compute_on_fail(required: bool, on_fail: &Value) -> &'static str {
    match on_fail.as_str() {
        Some("abort") => "abort",
        Some("continue") => "continue",
        _ if required => "abort",
        _ => "continue",
    }
}

fn build_execution_index(executed_outputs: &[Value]) -> HashMap<String, &Value> {
    let mut index = HashMap::new();
    for item in executed_outputs {
        if let Some(step_id) = get(item, "id").as_str().filter(|id| !id.is_empty()) {
            index.insert(step_id.to_string(), item);
        }
    }
    index
}

// ── Verification ───────────────────────────────────────────────────────────

fn safe_get_by_path<'a>(data: &'a Value, path: &str) -> Option<&'a Value> {
    if path.is_empty() {
        return None;
    }
    let mut cursor = data;
    for token in path.split('.').filter(|t| !t.is_empty()) {
        cursor = match cursor {
            Value::Object(map) => map.get(token)?,
            Value::Array(items) => {
                let idx = parse_index(token)?;
                if idx < 0 {
                    return None;
                }
                items.get(idx as usize)?
            }
            _ => return None,
        };
    }
    Some(cursor)
}

fn criteria_operator(criteria: &Value) -> Option<&'static str> {
    ["equals", "gt", "gte", "lt", "lte", "exists", "non_empty", "in"]
        .into_iter()
        .find(|op| criteria.get(*op).is_some())
}

/// Checks `success_criteria` (`{"path": "data.x", "<operator>": value}`)
/// against the output of a tool: verified | refuted | inconclusive | not_evaluated.
pub fn evaluate_success_criteria(output_payload: &Value, success_criteria: &Value) -> Value {
    if !truthy(success_criteria) {
        return json!({
            "status": "not_evaluated",
            "criteria": {},
            "observed": null,
            "reason": "No success_criteria provided.",
        });
    }

    let path = get(success_criteria, "path").as_str().unwrap_or("");
    let operator = criteria_operator(success_criteria);
    let (false, Some(operator)) = (path.is_empty(), operator) else {
        return json!({
            "status": "inconclusive",
            "criteria": success_criteria,
            "observed": null,
            "reason": "Malformed success_criteria.",
        });
    };

    let observed = safe_get_by_path(output_payload, path).unwrap_or(&NULL);
    let expected = get(success_criteria, operator);

    let ordered = |allowed: &[Ordering]| -> Result<bool, String> {
        if observed.is_null() {
            return Ok(false);
        }
        let symbol = match operator {
            "gt" => ">",
            "gte" => ">=",
            "lt" => "<",
            _ => "<=",
        };
        py_cmp(observed, expected, symbol).map(|ordering| allowed.contains(&ordering))
    };

    let passed: Result<bool, String> = match operator {
        "equals" => Ok(py_eq(observed, expected)),
        "gt" => ordered(&[Ordering::Greater]),
        "gte" => ordered(&[Ordering::Greater, Ordering::Equal]),
        "lt" => ordered(&[Ordering::Less]),
        "lte" => ordered(&[Ordering::Less, Ordering::Equal]),
        "exists" => Ok(!observed.is_null() == truthy(expected)),
        "non_empty" => {
            let is_non_empty = match observed {
                Value::String(s) => !s.is_empty(),
                Value::Array(a) => !a.is_empty(),
                Value::Object(o) => !o.is_empty(),
                _ => false,
            };
            Ok(is_non_empty == truthy(expected))
        }
        _ => py_in(observed, &or_default(expected, json!([]))),
    };

    match passed {
        Ok(passed) => json!({
            "status": if passed { "verified" } else { "refuted" },
            "criteria": success_criteria,
            "observed": observed,
            "reason": format!("Evaluated {operator} on path '{path}'."),
        }),
        Err(err) => json!({
            "status": "inconclusive",
            "criteria": success_criteria,
            "observed": observed,
            "reason": format!("Could not evaluate success_criteria: {err}"),
        }),
    }
}

/// Verification summary with nothing in it (direct tool calls, mock runs).
pub fn empty_verification_summary() -> Value {
    json!({
        "verified": [],
        "refuted": [],
        "inconclusive": [],
        "not_evaluated": [],
        "counts": {"verified": 0, "refuted": 0, "inconclusive": 0, "not_evaluated": 0},
    })
}

/// Groups the executed tool steps by the status of their verification.
pub fn summarize_verification(executed_outputs: &[Value]) -> Value {
    const STATUSES: [&str; 4] = ["verified", "refuted", "inconclusive", "not_evaluated"];
    let mut groups: HashMap<&str, Vec<Value>> = HashMap::new();

    for step in executed_outputs {
        if get(step, "type").as_str() != Some("tool") {
            continue;
        }
        let verification = get(step, "verification");
        let status = get(verification, "status").as_str().unwrap_or("");
        let status = STATUSES.into_iter().find(|s| *s == status).unwrap_or("not_evaluated");

        let or_text = |value: &Value, key: &str| value.get(key).cloned().unwrap_or_else(|| json!(""));
        groups.entry(status).or_default().push(json!({
            "id": get(step, "id"),
            "tool": get(step, "name"),
            "hypothesis": or_text(verification, "hypothesis"),
            "target": or_text(verification, "target"),
            "reason": or_text(verification, "reason"),
            "observed": get(verification, "observed"),
            "criteria": or_default(get(verification, "criteria"), json!({})),
            "ok": get(step, "ok"),
            "error": or_text(step, "error"),
            "depends_on": step.get("depends_on").cloned().unwrap_or_else(|| json!([])),
            "resolved_args": step.get("resolved_args").cloned().unwrap_or_else(|| json!({})),
            "attempt_count": step.get("attempt_count").cloned().unwrap_or_else(|| json!(0)),
        }));
    }

    let mut summary = Map::new();
    let mut counts = Map::new();
    for status in STATUSES {
        let items = groups.remove(status).unwrap_or_default();
        counts.insert(status.to_string(), json!(items.len()));
        summary.insert(status.to_string(), Value::Array(items));
    }
    summary.insert("counts".into(), Value::Object(counts));
    Value::Object(summary)
}

fn build_step_verification(step: &Value, tool_ok: bool, tool_data: &Value, tool_error: &str) -> Value {
    let success_criteria = or_default(get(step, "success_criteria"), json!({}));
    let hypothesis = text(get(step, "hypothesis"));
    let mut verification_target = text(get(step, "verification_target"));
    if verification_target.is_empty() {
        verification_target = hypothesis.clone();
    }

    if !tool_ok {
        let error = if tool_error.is_empty() { "unknown error" } else { tool_error };
        return json!({
            "status": "inconclusive",
            "target": verification_target,
            "hypothesis": hypothesis,
            "criteria": success_criteria,
            "observed": null,
            "reason": format!("Tool execution failed before verification: {error}"),
        });
    }

    let evaluated = evaluate_success_criteria(
        &json!({"ok": tool_ok, "data": or_default(tool_data, json!({})), "error": tool_error}),
        &success_criteria,
    );
    json!({
        "status": get(&evaluated, "status"),
        "target": verification_target,
        "hypothesis": hypothesis,
        "criteria": get(&evaluated, "criteria"),
        "observed": get(&evaluated, "observed"),
        "reason": get(&evaluated, "reason"),
    })
}

// ── Replan ─────────────────────────────────────────────────────────────────

fn should_replan(step: &Value, step_result: &Value, replan_count: usize, max_replans: usize) -> bool {
    if replan_count >= max_replans {
        return false;
    }

    // A failed tool in a critical step (abort policy) replans automatically,
    // whatever can_replan says: the error reaches the LLM as context so that
    // it proposes an alternative (another layer, fixed args...).
    if !truthy(get(step_result, "ok")) {
        let required = step.get("required").map(truthy).unwrap_or(true);
        return compute_on_fail(required, get(step, "on_fail")) == "abort";
    }

    // Step OK: replan only with can_replan and a refuted / inconclusive hypothesis.
    if !truthy(get(step, "can_replan")) {
        return false;
    }
    let status = text(get(get(step_result, "verification"), "status"));
    status == "refuted" || status == "inconclusive"
}

const REPLAN_LARGE_KEYS: [&str; 7] =
    ["items", "features", "results", "segments", "layers", "highlights", "pairs"];
const REPLAN_SAMPLE_SIZE: usize = 3;

/// Drops the massive arrays of the output of a step for the replan context.
fn truncate_output_for_replan(step: &Value) -> Value {
    let mut step = step.clone();
    // `step.get("output", {}) or step.get("data", {})`
    let source = if truthy(get(&step, "output")) { "output" } else { "data" };
    let mut data = step.get(source).cloned().unwrap_or_else(|| json!({}));

    if let Value::Object(map) = &mut data {
        let keys: Vec<String> = map.keys().cloned().collect();
        for key in keys {
            if !REPLAN_LARGE_KEYS.contains(&key.as_str()) {
                continue;
            }
            let Some(Value::Array(items)) = map.get_mut(&key) else { continue };
            let original_len = items.len();
            items.truncate(REPLAN_SAMPLE_SIZE);
            if original_len > REPLAN_SAMPLE_SIZE {
                map.insert(format!("{key}_total"), json!(original_len));
            }
        }
    }

    if let Value::Object(map) = &mut step {
        if map.contains_key("output") {
            map.insert("output".into(), data);
        } else if map.contains_key("data") {
            map.insert("data".into(), data);
        }
    }
    step
}

fn build_replan_execution_context(
    payload: &Value,
    executed_outputs: &[Value],
    failed_step: &Value,
    previous_plan: &Value,
    replan_count: usize,
) -> Value {
    let last = truncate_output_for_replan(failed_step);
    let name = py_str(get(failed_step, "name"));

    // The cause of the replan guides the LLM.
    let (replan_reason, replan_hint) = if !truthy(get(failed_step, "ok")) {
        let error = failed_step.get("error").map(py_str).unwrap_or_else(|| "unknown".into());
        (
            "tool_failed".to_string(),
            format!(
                "La tool '{name}' falló con error: {error}. \
                 Propón una estrategia alternativa: capa diferente, args corregidos, \
                 o tool distinta que consiga el mismo objetivo."
            ),
        )
    } else {
        let status = get(get(failed_step, "verification"), "status");
        let status = if truthy(status) { py_str(status) } else { "inconclusive".to_string() };
        (
            format!("hypothesis_{status}"),
            format!(
                "La hipótesis del step '{name}' fue {status}. \
                 Propón pasos alternativos que aporten evidencia suficiente para el objetivo."
            ),
        )
    };

    json!({
        "goal": payload.get("goal").cloned().unwrap_or_else(|| json!("")),
        "map_context": or_default(get(payload, "map_context"), json!({})),
        "replan_count": replan_count,
        "replan_reason": replan_reason,
        "replan_hint": replan_hint,
        "previous_plan_steps": previous_plan.get("steps").cloned().unwrap_or_else(|| json!([])),
        "executed_steps": executed_outputs.iter().map(truncate_output_for_replan).collect::<Vec<_>>(),
        "last_step": last,
    })
}

// ── Plan ───────────────────────────────────────────────────────────────────

fn plan_steps(plan: &Value) -> &[Value] {
    get(plan, "steps").as_array().map(Vec::as_slice).unwrap_or(&[])
}

fn is_tool_step(step: &Value) -> bool {
    get(step, "type").as_str() == Some("tool")
}

fn enforce_plan_limits(plan: &Value, max_tool_steps: usize) -> Result<()> {
    let tool_steps = plan_steps(plan).iter().filter(|s| is_tool_step(s)).count();
    if tool_steps > max_tool_steps {
        bail!("Planner produced too many tool steps: {tool_steps} > {max_tool_steps}");
    }
    Ok(())
}

/// Identity of a tool call: name + already resolved args.
fn step_cache_key(tool_name: &str, resolved_args: &Value) -> String {
    format!("{tool_name}|{}", to_sorted_json(resolved_args))
}

/// Groups the indexes of the tool steps in waves of parallel execution. Two
/// steps go in the same wave if neither depends on the other (by
/// `depends_on` or by `$step:` references).
pub fn compute_parallel_waves(steps: &[Value]) -> Vec<Vec<usize>> {
    // Ids are compared by their JSON text, so that only equal values match.
    let mut completed: HashSet<String> = HashSet::new();
    let mut waves = Vec::new();
    let mut remaining: Vec<usize> = (0..steps.len()).filter(|i| is_tool_step(&steps[*i])).collect();

    while !remaining.is_empty() {
        let mut wave = Vec::new();
        let mut next_remaining = Vec::new();

        for &idx in &remaining {
            let step = &steps[idx];
            let mut required: Vec<String> = get(step, "depends_on")
                .as_array()
                .map(|deps| deps.iter().map(Value::to_string).collect())
                .unwrap_or_default();
            required.extend(
                extract_step_references(get(step, "args")).into_iter().map(|id| Value::String(id).to_string()),
            );
            if required.iter().all(|id| completed.contains(id)) {
                wave.push(idx);
            } else {
                next_remaining.push(idx);
            }
        }

        if wave.is_empty() {
            // Circular or unresolvable dependencies: run the first one left.
            wave.push(remaining[0]);
            next_remaining = remaining[1..].to_vec();
        }

        for &idx in &wave {
            let id = get(&steps[idx], "id");
            if truthy(id) {
                completed.insert(id.to_string());
            }
        }
        waves.push(wave);
        remaining = next_remaining;
    }

    waves
}

// ── Tool step ──────────────────────────────────────────────────────────────

/// What every result of a step carries, whatever happened to it.
struct StepFrame<'a> {
    step: &'a Value,
    step_id: Value,
    tool_name: String,
    required: bool,
    hypothesis: String,
    verification_target: String,
    success_criteria: Value,
    depends_on: Value,
    on_fail: &'static str,
    can_replan: bool,
    timeout_s: Value,
}

#[derive(Default)]
struct Attempts {
    attempts: Vec<Value>,
    latency_ms: i64,
    latency_ms_total: i64,
}

impl StepFrame<'_> {
    fn result(
        &self,
        resolved_args: &Value,
        ok: bool,
        data: Value,
        error: &str,
        attempts: Attempts,
        extra: Option<&str>,
    ) -> Value {
        let verification = build_step_verification(self.step, ok, &data, error);
        let attempt_count = attempts.attempts.len();
        let mut result = json!({
            "id": self.step_id,
            "type": "tool",
            "name": self.tool_name,
            "required": self.required,
            "hypothesis": self.hypothesis,
            "verification_target": self.verification_target,
            "success_criteria": self.success_criteria,
            "depends_on": self.depends_on,
            "on_fail": self.on_fail,
            "can_replan": self.can_replan,
            "resolved_args": resolved_args,
            "ok": ok,
            "data": data,
            "error": if ok { "" } else { error },
            "timeout_s": self.timeout_s,
            "attempts": attempts.attempts,
            "attempt_count": attempt_count,
            "latency_ms": attempts.latency_ms,
            "latency_ms_total": attempts.latency_ms_total,
            "verification": verification,
        });
        if let Some(flag) = extra {
            result[flag] = json!(true);
        }
        result
    }
}

/// Unavailable dependency or unresolved reference: the step fails without
/// running and its policy (on_fail / replan) decides what happens to the run,
/// instead of bringing it down even when the step is optional.
async fn skip_step(
    ctx: &Ctx,
    run_id: i64,
    frame: &StepFrame<'_>,
    args: &Value,
    reason: String,
) -> Result<Value> {
    log_step(
        ctx.db(),
        run_id,
        "tool",
        &frame.tool_name,
        json!({"args": args}),
        json!({"ok": false, "skipped": true}),
        0,
        &reason,
    )
    .await?;
    Ok(frame.result(args, false, json!({}), &reason, Attempts::default(), Some("skipped")))
}

/// Runs a tool step and returns its result.
///
/// `results_cache` (read only here) keeps the data of the calls that already
/// went well in this run. After a replan the new plan is walked from the
/// start, but identical steps (same tool and same args) reuse the result
/// instead of querying the database again. GIS tools are read only, so the
/// result is the same.
async fn execute_tool_step(
    ctx: &Ctx,
    run_id: i64,
    agent: &Agent,
    step: &Value,
    payload: &Value,
    executed_outputs: &[Value],
    results_cache: &HashMap<String, Value>,
) -> Result<Value> {
    let settings = ctx.settings();
    let required = step.get("required").map(truthy).unwrap_or(true);
    let step_id = text(get(step, "id"));
    let tool_name = text(get(step, "name"));
    if tool_name.is_empty() {
        bail!("Planner produced a tool step without name");
    }
    let timeout_s = or_default(get(step, "timeout_s"), json!(0));
    let timeout = as_f64(&timeout_s).unwrap_or(0.0);
    let max_retries = match step.get("max_retries") {
        Some(value) if truthy(value) => as_i64(value).unwrap_or(0),
        Some(_) => 0,
        None => settings.step_max_retries,
    }
    .max(0);
    let retry_backoff_s = match step.get("retry_backoff_s") {
        Some(value) if truthy(value) => as_f64(value).unwrap_or(0.0),
        Some(_) => 0.0,
        None => settings.step_retry_backoff_s,
    };

    let frame = StepFrame {
        step,
        step_id: if step_id.is_empty() { Value::Null } else { json!(step_id) },
        tool_name: tool_name.clone(),
        required,
        hypothesis: text(get(step, "hypothesis")),
        verification_target: text(get(step, "verification_target")),
        success_criteria: or_default(get(step, "success_criteria"), json!({})),
        depends_on: or_default(get(step, "depends_on"), json!([])),
        on_fail: compute_on_fail(required, get(step, "on_fail")),
        can_replan: truthy(get(step, "can_replan")),
        timeout_s,
    };
    let label = if step_id.is_empty() { &tool_name } else { &step_id };

    let args = Value::Object(enrich_tool_args_from_payload(
        &tool_name,
        &or_default(get(step, "args"), json!({})),
        payload,
    ));


    let executed_by_id = build_execution_index(executed_outputs);
    let depends_on = frame.depends_on.as_array().cloned().unwrap_or_default();
    let missing_dependencies: Vec<Value> = depends_on
        .into_iter()
        .filter(|dep| !dep.as_str().is_some_and(|id| executed_by_id.contains_key(id)))
        .collect();
    if !missing_dependencies.is_empty() {
        let reason =
            format!("Step {label} depends on unavailable steps: {}", py_list_repr(&missing_dependencies));
        return skip_step(ctx, run_id, &frame, &args, reason).await;
    }

    let mut referenced_steps = extract_step_references(&args);
    referenced_steps.sort();
    referenced_steps.dedup();
    let missing_references: Vec<Value> = referenced_steps
        .into_iter()
        .filter(|id| !executed_by_id.contains_key(id))
        .map(Value::String)
        .collect();
    if !missing_references.is_empty() {
        let reason =
            format!("Step {label} references unavailable steps: {}", py_list_repr(&missing_references));
        return skip_step(ctx, run_id, &frame, &args, reason).await;
    }

    let resolved_args = match resolve_step_references(&args, &executed_by_id) {
        Ok(resolved) => resolved,
        Err(err) => return skip_step(ctx, run_id, &frame, &args, format!("Step {label}: {err}")).await,
    };

    ensure_tool_allowed(agent, &tool_name)?;

    if let Some(cached) = results_cache.get(&step_cache_key(&tool_name, &resolved_args)) {
        log_step(
            ctx.db(),
            run_id,
            "tool",
            &tool_name,
            json!({"args": resolved_args}),
            json!({"ok": true, "reused": true}),
            0,
            "",
        )
        .await?;
        return Ok(frame.result(&resolved_args, true, cached.clone(), "", Attempts::default(), Some("reused")));
    }

    let mut attempts = Attempts::default();
    let mut last_ok = false;
    let mut last_data = json!({});
    let mut last_error = String::new();

    for attempt in 0..=max_retries {
        if attempt > 0 && retry_backoff_s > 0.0 {
            tokio::time::sleep(Duration::from_secs_f64(retry_backoff_s)).await;
        }

        let attempt_started_at = Instant::now();
        let (tool_res, latency_ms) = invoke_tool(ctx, run_id, &tool_name, &resolved_args, timeout).await?;
        let elapsed_ms = attempt_started_at.elapsed().as_millis() as i64;
        let elapsed_s = elapsed_ms as f64 / 1000.0;

        attempts.latency_ms_total += latency_ms;
        attempts.latency_ms = latency_ms;

        // The deadline is enforced in PostgreSQL (statement_timeout), which
        // cancels the query; the check by time covers the tools that do not
        // go through the GIS database.
        let has_timeout = truthy(&frame.timeout_s);
        let cancelled_by_deadline = has_timeout && !tool_res.ok && DEADLINE_ERROR_RE.is_match(&tool_res.error);
        let timeout_exceeded = has_timeout && (elapsed_s > timeout || cancelled_by_deadline);
        attempts.attempts.push(json!({
            "attempt": attempt + 1,
            "ok": tool_res.ok,
            "error": tool_res.error,
            "latency_ms": latency_ms,
            "elapsed_ms": elapsed_ms,
            "timeout_exceeded": timeout_exceeded,
        }));

        last_ok = tool_res.ok;
        last_data = tool_res.data;
        last_error = tool_res.error;

        if timeout_exceeded {
            if attempt < max_retries {
                continue;
            }
            last_ok = false;
            last_error = format!("step timeout exceeded: {elapsed_s:.3}s > {timeout:.3}s");
            break;
        }
        if last_ok || attempt >= max_retries {
            break;
        }
    }

    if last_error.is_empty() {
        last_error = "tool failed".to_string();
    }
    Ok(frame.result(
        &resolved_args,
        last_ok,
        or_default(&last_data, json!({})),
        &last_error,
        attempts,
        None,
    ))
}

/// Runs the steps of a wave concurrently (at most [`MAX_PARALLEL_STEPS`] at a
/// time) and returns the results in the order of `wave_indices`.
async fn execute_wave(
    ctx: &Ctx,
    run_id: i64,
    agent: &Agent,
    wave_indices: &[usize],
    steps: &[Value],
    payload: &Value,
    executed_outputs: &[Value],
    results_cache: &HashMap<String, Value>,
) -> Result<Vec<Value>> {
    // Boxed up front: a closure-built stream of borrowing futures does not
    // come out as `Send`, and the run must be spawnable.
    let pending: Vec<BoxFuture<'_, (usize, Result<Value>)>> = wave_indices
        .iter()
        .enumerate()
        .map(|(position, &idx)| {
            let step = &steps[idx];
            async move {
                let result =
                    execute_tool_step(ctx, run_id, agent, step, payload, executed_outputs, results_cache).await;
                (position, result)
            }
            .boxed()
        })
        .collect();
    let mut results: Vec<(usize, Result<Value>)> =
        futures::stream::iter(pending).buffer_unordered(MAX_PARALLEL_STEPS).collect().await;
    results.sort_by_key(|(position, _)| *position);
    results.into_iter().map(|(_, result)| result).collect()
}

fn append_plan_history(plan_history: &mut Vec<Value>, plan: &Value, label: &str) {
    plan_history.push(json!({
        "label": label,
        "steps": plan.get("steps").cloned().unwrap_or_else(|| json!([])),
        "_meta": plan.get("_meta").cloned().unwrap_or_else(|| json!({})),
    }));
}

// ── Run ────────────────────────────────────────────────────────────────────

/// Executes a run to the end (plan → execute → verify → replan → synthesize →
/// persist memory) and returns the updated row. Failures of the run itself
/// are recorded in the run (status `failed`), not returned as `Err`; `Err` is
/// only for infrastructure errors (the run does not exist, the database is down).
///
/// `ctx` is the base context (no agent needed): the runner loads the agent of
/// the run and applies its `llm_model`.
pub async fn execute_run(ctx: &Ctx, run_id: i64) -> Result<Run> {
    execute_run_with(ctx, run_id, &DefaultLlm).await
}

/// [`execute_run`] with the given planner and synthesizer.
pub async fn execute_run_with(ctx: &Ctx, run_id: i64, llm: &dyn RunLlm) -> Result<Run> {
    let mut run = Run::get(ctx.db(), run_id).await?.ok_or_else(|| anyhow!("Run {run_id} does not exist"))?;
    let agent = Agent::get(ctx.db(), run.agent_id)
        .await?
        .ok_or_else(|| anyhow!("Agent {} does not exist", run.agent_id))?;

    // An agent can set its own model; planner and synthesizer use it during
    // this execution without touching the global configuration.
    let model = agent.llm_model.trim();
    let base = if model.is_empty() { ctx.clone() } else { llm.with_model(ctx, model).await? };
    // Every tool uses the connections and the layer catalog of the agent.
    let agent = Arc::new(agent);
    let ctx = base.with_agent(agent.clone());

    let (status, started_at): (String, Option<chrono::DateTime<chrono::Utc>>) = sqlx::query_as(
        "UPDATE runs SET status = 'running', started_at = now() WHERE id = $1 RETURNING status, started_at",
    )
    .bind(run_id)
    .fetch_one(ctx.db())
    .await?;
    run.status = status;
    run.started_at = started_at;

    log_step(
        ctx.db(),
        run_id,
        "system",
        "run.start",
        json!({"agent_id": run.agent_id, "user_id": run.user_id}),
        json!({"status": "running"}),
        0,
        "",
    )
    .await?;

    if let Err(err) = run_cycle(&ctx, &run, &agent, llm).await {
        let error = format!("{err:#}");
        sqlx::query("UPDATE runs SET status = 'failed', error = $2, ended_at = now() WHERE id = $1")
            .bind(run_id)
            .bind(&error)
            .execute(ctx.db())
            .await?;
        persist_run_intelligence(&ctx, run_id).await?;
        log_step(ctx.db(), run_id, "error", "exception", json!({}), json!({}), 0, &error).await?;
    }

    Run::get(ctx.db(), run_id).await?.ok_or_else(|| anyhow!("Run {run_id} does not exist"))
}

/// Stores the outcome of the run. `final_text` None leaves the stored one.
async fn save_outcome(
    ctx: &Ctx,
    run_id: i64,
    output: &Value,
    final_text: Option<&str>,
    status: &str,
    error: &str,
) -> Result<()> {
    sqlx::query(
        "UPDATE runs SET output_json = $2, final_text = COALESCE($3, final_text), status = $4, \
         error = $5, ended_at = now() WHERE id = $1",
    )
    .bind(run_id)
    .bind(output)
    .bind(final_text)
    .bind(status)
    .bind(error)
    .execute(ctx.db())
    .await?;
    persist_run_intelligence(ctx, run_id).await?;
    log_step(ctx.db(), run_id, "system", "run.end", json!({}), json!({"status": status}), 0, "").await?;
    Ok(())
}

/// The three modes of a run: direct `tool_call`, `goal` (planner) and echo.
async fn run_cycle(ctx: &Ctx, run: &Run, agent: &Agent, llm: &dyn RunLlm) -> Result<()> {
    let payload = or_default(&run.input_json, json!({}));
    if !payload.is_object() {
        bail!("input_json must be an object");
    }

    let tool_call = get(&payload, "tool_call");
    if truthy(tool_call) {
        return run_tool_call(ctx, run, agent, tool_call).await;
    }

    let goal = text(get(&payload, "goal"));
    if !goal.is_empty() {
        return run_goal(ctx, run, agent, llm, &payload, &goal).await;
    }

    let fallback = json!({
        "ok": true,
        "echo": payload,
        "agent_name": agent.name,
        "verification_summary": empty_verification_summary(),
    });
    log_step(ctx.db(), run.id, "result", "mock.result", json!({}), fallback.clone(), 0, "").await?;
    save_outcome(ctx, run.id, &fallback, None, "succeeded", "").await
}

async fn run_tool_call(ctx: &Ctx, run: &Run, agent: &Agent, tool_call: &Value) -> Result<()> {
    let tool_name = text(get(tool_call, "name"));
    let args = or_default(get(tool_call, "args"), json!({}));
    if tool_name.is_empty() {
        bail!("tool_call.name is required");
    }
    ensure_tool_allowed(agent, &tool_name)?;

    let (tool_res, _latency_ms) = invoke_tool(ctx, run.id, &tool_name, &args, 0.0).await?;

    let result = json!({
        "ok": tool_res.ok,
        "tool": tool_name,
        "data": tool_res.data,
        "error": tool_res.error,
        "verification_summary": empty_verification_summary(),
    });
    log_step(
        ctx.db(),
        run.id,
        "result",
        "tool.result",
        json!({"tool_call": tool_call}),
        result.clone(),
        0,
        "",
    )
    .await?;

    let (status, error) = if tool_res.ok {
        ("succeeded", "")
    } else if tool_res.error.is_empty() {
        ("failed", "tool failed")
    } else {
        ("failed", tool_res.error.as_str())
    };
    save_outcome(ctx, run.id, &result, Some(""), status, error).await
}

/// LLM usage of the run, by stage.
#[derive(Default)]
struct LlmUsage {
    stages: Vec<Value>,
    calls: Vec<Value>,
}

impl LlmUsage {
    /// Records the usage of a stage and returns its latency.
    fn stage(&mut self, stage: &str, calls: Vec<Value>) -> i64 {
        let summary = summarize_llm_usage(&calls);
        let latency_ms = get(&summary, "latency_ms").as_i64().unwrap_or(0);
        let mut entry = Map::new();
        entry.insert("stage".into(), json!(stage));
        if let Value::Object(summary) = summary {
            entry.extend(summary);
        }
        self.stages.push(Value::Object(entry));
        self.calls.extend(calls);
        latency_ms
    }
}

fn collected(sink: &geoagents_common::ctx::UsageSink) -> Vec<Value> {
    sink.lock().map(|calls| calls.clone()).unwrap_or_default()
}

async fn run_goal(
    ctx: &Ctx,
    run: &Run,
    agent: &Agent,
    llm: &dyn RunLlm,
    payload: &Value,
    goal: &str,
) -> Result<()> {
    let settings = ctx.settings();
    let mut usage = LlmUsage::default();

    let (usage_ctx, sink) = ctx.collecting_usage();
    let mut plan = llm.plan_run(&usage_ctx, run, agent, payload, None).await?;
    let plan_latency_ms = usage.stage("plan", collected(&sink));
    enforce_plan_limits(&plan, settings.max_planner_tool_steps)?;

    let mut plan_history = Vec::new();
    append_plan_history(&mut plan_history, &plan, "initial");

    log_step(
        ctx.db(),
        run.id,
        "llm",
        "llm.plan",
        json!({"goal": goal, "execution_context": {}}),
        plan.clone(),
        plan_latency_ms,
        "",
    )
    .await?;

    let mut executed_outputs: Vec<Value> = Vec::new();
    // Data of the calls that already went well, so that they are not repeated
    // when a replan includes the same step again.
    let mut results_cache: HashMap<String, Value> = HashMap::new();
    let mut replan_count = 0usize;

    loop {
        let steps = plan_steps(&plan).to_vec();
        let mut new_plan = None;

        for wave_indices in compute_parallel_waves(&steps) {
            let wave_results = execute_wave(
                ctx,
                run.id,
                agent,
                &wave_indices,
                &steps,
                payload,
                &executed_outputs,
                &results_cache,
            )
            .await?;

            // Results join the context in plan order.
            for step_result in &wave_results {
                executed_outputs.push(step_result.clone());
                if truthy(get(step_result, "ok")) && !truthy(get(step_result, "reused")) {
                    let key = step_cache_key(
                        get(step_result, "name").as_str().unwrap_or(""),
                        &or_default(get(step_result, "resolved_args"), json!({})),
                    );
                    results_cache.insert(key, or_default(get(step_result, "data"), json!({})));
                }
            }

            // Replan / abort are decided in plan order.
            let empty_step = json!({});
            let mut replan_step = None;
            let mut abort_step = None;
            for step_result in &wave_results {
                let step = steps
                    .iter()
                    .rev()
                    .find(|s| is_tool_step(s) && get(s, "id") == get(step_result, "id"))
                    .unwrap_or(&empty_step);
                if should_replan(step, step_result, replan_count, settings.max_replans) {
                    replan_step = Some(step_result);
                    break;
                }
                if !truthy(get(step_result, "ok")) && get(step_result, "on_fail").as_str() == Some("abort") {
                    abort_step = Some(step_result);
                }
            }

            if let Some(step_result) = replan_step {
                replan_count += 1;
                let execution_context = build_replan_execution_context(
                    payload,
                    &executed_outputs,
                    step_result,
                    &plan,
                    replan_count,
                );
                let step_input = json!({"goal": goal, "execution_context": execution_context});
                log_step(ctx.db(), run.id, "llm", "llm.replan.request", step_input.clone(), json!({}), 0, "")
                    .await?;
                let (usage_ctx, sink) = ctx.collecting_usage();
                let replanned = llm.plan_run(&usage_ctx, run, agent, payload, Some(&execution_context)).await?;
                let label = format!("replan_{replan_count}");
                let replan_latency_ms = usage.stage(&label, collected(&sink));
                enforce_plan_limits(&replanned, settings.max_planner_tool_steps)?;
                append_plan_history(&mut plan_history, &replanned, &label);
                log_step(
                    ctx.db(),
                    run.id,
                    "llm",
                    "llm.replan",
                    step_input,
                    replanned.clone(),
                    replan_latency_ms,
                    "",
                )
                .await?;
                new_plan = Some(replanned);
                break;
            }

            if let Some(step) = abort_step {
                bail!(
                    "Tool step failed with abort policy: {} -> {}",
                    py_str(get(step, "name")),
                    py_str(get(step, "error"))
                );
            }
        }

        match new_plan {
            Some(replanned) => plan = replanned,
            None => break,
        }
    }

    let (usage_ctx, sink) = ctx.collecting_usage();
    let session_context = llm.build_session_context(&usage_ctx, run).await;
    let language = match get(payload, "language") {
        value if truthy(value) => py_str(value),
        _ => String::new(),
    };
    let synthesis = llm
        .synthesize_run(
            &usage_ctx,
            SynthesisInput {
                goal,
                agent_name: &agent.name,
                agent_profile: &agent.profile,
                plan: &plan,
                step_outputs: &executed_outputs,
                session_context: session_context.as_deref(),
                language: &language,
            },
        )
        .await?;
    let synth_latency_ms = usage.stage("synthesize", collected(&sink));
    let final_text = match synthesis.get("final_text") {
        Some(Value::String(s)) => s.clone(),
        Some(other) => py_str(other),
        None => bail!("'final_text'"),
    };

    // What to highlight on the map: layer + ids taken from the results of
    // the tools. The LLM writes no SQL.
    let map_selection = build_map_selection(&executed_outputs, agent.layers(), Some(&plan));

    log_step(
        ctx.db(),
        run.id,
        "llm",
        "llm.synthesize",
        json!({"goal": goal, "step_outputs": executed_outputs}),
        json!({"final_text": final_text}),
        synth_latency_ms,
        "",
    )
    .await?;

    let verification_summary = summarize_verification(&executed_outputs);
    let total = summarize_llm_usage(&usage.calls);

    let result = json!({
        "ok": true,
        "goal": goal,
        "plan": plan,
        "plan_history": plan_history,
        "replan_count": replan_count,
        "executed_outputs": executed_outputs,
        "verification_summary": verification_summary,
        "final_text": final_text,
        "map_selection": map_selection,
        "llm_usage": {"stages": usage.stages, "total": total},
    });

    log_step(ctx.db(), run.id, "result", "planner.result", json!({"goal": goal}), result.clone(), 0, "").await?;
    save_outcome(ctx, run.id, &result, Some(&final_text), "succeeded", "").await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step_result(id: &str, data: Value) -> Value {
        json!({"id": id, "type": "tool", "name": "t", "ok": true, "data": data})
    }

    #[test]
    fn resolves_step_references() {
        let s1 = step_result("s1", json!({"items": [{"id": 7, "lon": -6.0}], "n": 2}));
        let outputs = vec![s1];
        let index = build_execution_index(&outputs);
        let args = json!({
            "id": "$step:s1.data.items.0.id",
            "point": {"lon": "$step:s1.data.items.0.lon"},
            "list": ["$step:s1.data.n", "plain", 3],
        });
        assert_eq!(
            resolve_step_references(&args, &index).unwrap(),
            json!({"id": 7, "point": {"lon": -6.0}, "list": [2, "plain", 3]})
        );
        assert_eq!(extract_step_references(&args), vec!["s1", "s1", "s1"]);

        let err = |reference: &str| resolve_step_references(&json!(reference), &index).unwrap_err();
        assert_eq!(err("$step:s1"), "Invalid step reference: $step:s1");
        assert_eq!(err("$step:s9.data"), "Reference to unavailable step id: s9");
        assert_eq!(
            err("$step:s1.data.items.x"),
            "Invalid list index in reference $step:s1.data.items.x: x"
        );
        assert_eq!(
            err("$step:s1.data.items.4"),
            "List index out of bounds in reference $step:s1.data.items.4: 4"
        );
        assert_eq!(err("$step:s1.data.nope"), "Missing field in reference $step:s1.data.nope: nope");
        assert_eq!(
            err("$step:s1.data.n.deep"),
            "Cannot traverse token 'deep' in reference $step:s1.data.n.deep"
        );
    }

    #[test]
    fn evaluates_success_criteria() {
        let output = json!({"ok": true, "data": {"path_found": true, "n": 3, "items": [], "name": "x"}, "error": ""});
        let status = |criteria: Value| {
            evaluate_success_criteria(&output, &criteria)["status"].as_str().unwrap().to_string()
        };
        assert_eq!(status(json!({})), "not_evaluated");
        assert_eq!(status(json!({"path": "data.n"})), "inconclusive");
        assert_eq!(status(json!({"equals": 3})), "inconclusive");
        assert_eq!(status(json!({"path": "data.path_found", "equals": true})), "verified");
        assert_eq!(status(json!({"path": "data.path_found", "equals": false})), "refuted");
        assert_eq!(status(json!({"path": "data.n", "equals": 3.0})), "verified");
        assert_eq!(status(json!({"path": "data.n", "gt": 2})), "verified");
        assert_eq!(status(json!({"path": "data.n", "gt": 3})), "refuted");
        assert_eq!(status(json!({"path": "data.n", "gte": 3})), "verified");
        assert_eq!(status(json!({"path": "data.n", "lt": 3})), "refuted");
        assert_eq!(status(json!({"path": "data.n", "lte": 3})), "verified");
        assert_eq!(status(json!({"path": "data.missing", "gt": 0})), "refuted");
        assert_eq!(status(json!({"path": "data.missing", "exists": false})), "verified");
        assert_eq!(status(json!({"path": "data.n", "exists": true})), "verified");
        assert_eq!(status(json!({"path": "data.items", "non_empty": true})), "refuted");
        assert_eq!(status(json!({"path": "data.name", "non_empty": true})), "verified");
        assert_eq!(status(json!({"path": "data.n", "in": [1, 3]})), "verified");
        assert_eq!(status(json!({"path": "data.n", "in": []})), "refuted");

        let evaluated = evaluate_success_criteria(&output, &json!({"path": "data.name", "gt": 2}));
        assert_eq!(evaluated["status"], "inconclusive");
        assert_eq!(
            evaluated["reason"],
            "Could not evaluate success_criteria: '>' not supported between instances of 'str' and 'int'"
        );
        let evaluated = evaluate_success_criteria(&output, &json!({"path": "data.path_found", "equals": true}));
        assert_eq!(evaluated["reason"], "Evaluated equals on path 'data.path_found'.");
        assert_eq!(evaluated["observed"], true);
    }

    #[test]
    fn groups_steps_in_waves() {
        let steps = vec![
            json!({"id": "s1", "type": "tool", "args": {}}),
            json!({"id": "s2", "type": "tool", "args": {}}),
            json!({"id": "s3", "type": "tool", "depends_on": ["s1"], "args": {}}),
            json!({"id": "s4", "type": "tool", "args": {"x": "$step:s3.data.n"}}),
            json!({"type": "final"}),
        ];
        assert_eq!(compute_parallel_waves(&steps), vec![vec![0, 1], vec![2], vec![3]]);

        // Unresolvable dependencies: one step at a time, in plan order.
        let steps = vec![
            json!({"id": "a", "type": "tool", "depends_on": ["b"]}),
            json!({"id": "b", "type": "tool", "depends_on": ["a"]}),
        ];
        assert_eq!(compute_parallel_waves(&steps), vec![vec![0], vec![1]]);
    }

    #[test]
    fn replan_policy() {
        let failed = json!({"ok": false});
        assert!(should_replan(&json!({"on_fail": "abort"}), &failed, 0, 1));
        assert!(should_replan(&json!({}), &failed, 0, 1));
        assert!(!should_replan(&json!({"on_fail": "abort"}), &failed, 1, 1));
        assert!(!should_replan(&json!({"on_fail": "continue"}), &failed, 0, 1));
        assert!(!should_replan(&json!({"required": false}), &failed, 0, 1));

        let refuted = json!({"ok": true, "verification": {"status": "refuted"}});
        assert!(should_replan(&json!({"can_replan": true}), &refuted, 0, 1));
        assert!(!should_replan(&json!({}), &refuted, 0, 1));
        let verified = json!({"ok": true, "verification": {"status": "verified"}});
        assert!(!should_replan(&json!({"can_replan": true}), &verified, 0, 1));
    }

    #[test]
    fn replan_context_truncates_large_arrays() {
        let step = json!({"id": "s1", "name": "spatial.query_layer", "ok": false, "error": "boom",
                          "data": {"items": [1, 2, 3, 4, 5], "features": [1], "n": 9}});
        let context = build_replan_execution_context(
            &json!({"goal": "g"}),
            std::slice::from_ref(&step),
            &step,
            &json!({"steps": [{"type": "final"}]}),
            1,
        );
        assert_eq!(context["replan_reason"], "tool_failed");
        assert!(context["replan_hint"].as_str().unwrap().contains("falló con error: boom"));
        assert_eq!(
            context["last_step"]["data"],
            json!({"items": [1, 2, 3], "features": [1], "n": 9, "items_total": 5})
        );
        assert_eq!(context["executed_steps"][0]["data"]["items_total"], 5);
        assert_eq!(context["map_context"], json!({}));
        assert_eq!(context["previous_plan_steps"], json!([{"type": "final"}]));

        let refuted = json!({"name": "t", "ok": true, "verification": {"status": "refuted"}});
        let context = build_replan_execution_context(&json!({}), &[], &refuted, &json!({}), 1);
        assert_eq!(context["replan_reason"], "hypothesis_refuted");
    }

    #[test]
    fn enriches_map_tools_with_the_view() {
        let payload = json!({"map_context": {"bbox": {"west": 1}, "zoom": 0}});
        let args = enrich_tool_args_from_payload("spatial.summary", &json!({}), &payload);
        assert_eq!(Value::Object(args), json!({"bbox": {"west": 1}, "zoom": 0}));
        let args = enrich_tool_args_from_payload("spatial.query_layer", &json!({"bbox": 5}), &payload);
        assert_eq!(Value::Object(args), json!({"bbox": 5}));
        let args = enrich_tool_args_from_payload("spatial.nearby", &json!({}), &payload);
        assert!(args.is_empty());
    }

    #[test]
    fn python_like_texts() {
        assert_eq!(py_list_repr(&[json!("s1"), json!("it's")]), "['s1', 'it\\'s']");
        assert_eq!(format!("{:.3}s > {:.3}s", 5.0f64, 5.0f64), "5.000s > 5.000s");
        assert_eq!(step_cache_key("t", &json!({"b": 1, "a": 2})), step_cache_key("t", &json!({"a": 2, "b": 1})));
    }
}
