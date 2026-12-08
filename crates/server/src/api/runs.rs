//! `/api/runs/`: creation, execution, progress, trace and feedback of runs.
//! Port of the run parts of agents_core/serializers.py and views.py.

use std::collections::HashMap;
use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::{Method, StatusCode};
use geoagents_common::models::{Agent, Episode, Run, RunMemory, RunStep, User};
use geoagents_common::util::{as_i64, truthy};
use geoagents_core::background::Launch;
use geoagents_core::map_selection::{selection_for_run, selection_to_features};
use serde_json::{json, Map, Value};
use sqlx::{PgPool, Postgres, QueryBuilder};

use super::{
    add_error, char_field, fetch_visible_agent, no_content, options_response, parse_pk, require_object, FieldErrors,
    NULL, REQUIRED,
};
use crate::auth::require_user;
use crate::resp::{self, get_or, get_truthy, opt_ts, py_str, py_type_name, ts, Fail, HttpResult, Req};
use crate::AppState;

const VERIFICATION_KEYS: [&str; 4] = ["verified", "refuted", "inconclusive", "not_evaluated"];

// ── Verification summaries ─────────────────────────────────────────────────

fn empty_verification_item() -> Value {
    json!({
        "id": "", "tool": "", "hypothesis": "", "target": "", "reason": "", "observed": null,
        "criteria": {}, "ok": null, "error": "", "depends_on": [], "resolved_args": {}, "attempt_count": 0,
    })
}

fn empty_verification_summary() -> Value {
    json!({
        "verified": [], "refuted": [], "inconclusive": [], "not_evaluated": [],
        "counts": {"verified": 0, "refuted": 0, "inconclusive": 0, "not_evaluated": 0},
    })
}

/// Always the four lists and their counts, whatever was stored.
pub fn normalize_verification_summary(summary: &Value, ensure_placeholder: bool) -> Value {
    let mut normalized = Map::new();
    let mut counts = Map::new();
    let mut any = false;
    for key in VERIFICATION_KEYS {
        let items = summary.get(key).and_then(Value::as_array).cloned().unwrap_or_default();
        any |= !items.is_empty();
        counts.insert(key.to_string(), json!(items.len()));
        normalized.insert(key.to_string(), Value::Array(items));
    }
    if ensure_placeholder && !any {
        normalized.insert("not_evaluated".into(), json!([empty_verification_item()]));
        counts.insert("not_evaluated".into(), json!(1));
    }
    normalized.insert("counts".into(), Value::Object(counts));
    Value::Object(normalized)
}

/// The executed steps of a run output with every key of the contract.
pub fn normalize_executed_outputs(raw_steps: &Value) -> Vec<Value> {
    let Some(steps) = raw_steps.as_array() else { return Vec::new() };
    steps
        .iter()
        .map(|step| {
            let verification = get_truthy(step, "verification", json!({}));
            let success_criteria = get_truthy(step, "success_criteria", json!({}));
            json!({
                "id": step.get("id"),
                "type": step.get("type"),
                "name": step.get("name"),
                "ok": step.get("ok"),
                "data": get_or(step, "data", json!({})),
                "error": get_or(step, "error", json!("")),
                "required": get_or(step, "required", json!(true)),
                "depends_on": get_or(step, "depends_on", json!([])),
                "resolved_args": get_or(step, "resolved_args", json!({})),
                "attempts": get_or(step, "attempts", json!([])),
                "attempt_count": get_or(step, "attempt_count", json!(0)),
                "latency_ms": get_or(step, "latency_ms", json!(0)),
                "latency_ms_total": get_or(step, "latency_ms_total", json!(0)),
                "success_criteria": success_criteria,
                "verification": {
                    "status": get_or(&verification, "status", json!("not_evaluated")),
                    "reason": get_or(&verification, "reason", json!("")),
                    "target": get_or(&verification, "target", json!("")),
                    "criteria": get_or(&verification, "criteria", success_criteria.clone()),
                    "observed": verification.get("observed"),
                    "hypothesis": get_or(&verification, "hypothesis", get_or(step, "hypothesis", json!(""))),
                },
            })
        })
        .collect()
}

/// Summary derived from the steps, for runs that stored none.
fn verification_from_outputs(executed_outputs: &[Value]) -> Value {
    let mut summary = empty_verification_summary();
    for step in executed_outputs.iter().filter(|step| step["type"] == "tool") {
        let verification = get_truthy(step, "verification", json!({}));
        let status = verification
            .get("status")
            .and_then(Value::as_str)
            .filter(|status| VERIFICATION_KEYS.contains(status))
            .unwrap_or("not_evaluated");
        let item = json!({
            "id": step.get("id"),
            "tool": step.get("name"),
            "hypothesis": get_or(&verification, "hypothesis", json!("")),
            "target": get_or(&verification, "target", json!("")),
            "reason": get_or(&verification, "reason", json!("")),
            "observed": verification.get("observed"),
            "criteria": get_truthy(&verification, "criteria", json!({})),
            "ok": step.get("ok"),
            "error": get_or(step, "error", json!("")),
            "depends_on": get_or(step, "depends_on", json!([])),
            "resolved_args": get_or(step, "resolved_args", json!({})),
            "attempt_count": get_or(step, "attempt_count", json!(0)),
        });
        if let Some(list) = summary[status].as_array_mut() {
            list.push(item);
        }
    }
    summary
}

// ── Representations ────────────────────────────────────────────────────────

pub fn run_memory_json(memory: &RunMemory) -> Value {
    json!({
        "normalized_goal": memory.normalized_goal,
        "goal_signature": memory.goal_signature,
        "domain": memory.domain,
        "analysis_types": memory.analysis_types,
        "layers": memory.layers,
        "tools_used": memory.tools_used,
        "tool_sequence_signature": memory.tool_sequence_signature,
        "final_plan": memory.final_plan,
        "plan_history": memory.plan_history,
        "structured_results": memory.structured_results,
        "verification_summary": normalize_verification_summary(&memory.verification_summary, false),
        "verification_status": memory.verification_status,
        "outcome": memory.outcome,
        "errors": memory.errors,
        "failure_modes": memory.failure_modes,
        "replans": memory.replans,
        "created_at": ts(&memory.created_at),
        "updated_at": ts(&memory.updated_at),
    })
}

pub fn episode_json(episode: &Episode) -> Value {
    json!({
        "normalized_goal": episode.normalized_goal,
        "goal_signature": episode.goal_signature,
        "domain": episode.domain,
        "analysis_types": episode.analysis_types,
        "tools_used": episode.tools_used,
        "tool_sequence": episode.tool_sequence,
        "tool_sequence_signature": episode.tool_sequence_signature,
        "outcome_status": episode.outcome_status,
        "verification_status": episode.verification_status,
        "success": episode.success,
        "failure_mode": episode.failure_mode,
        "failure_modes": episode.failure_modes,
        "recommended_strategy": episode.recommended_strategy,
        "verification_summary": normalize_verification_summary(&episode.verification_summary, false),
        "evidence": episode.evidence,
        "replan_count": episode.replan_count,
        "created_at": ts(&episode.created_at),
        "updated_at": ts(&episode.updated_at),
    })
}

pub fn step_json(step: &RunStep) -> Value {
    json!({
        "id": step.id,
        "run": step.run_id,
        "idx": step.idx,
        "kind": step.kind,
        "name": step.name,
        "input_json": step.input_json,
        "output_json": step.output_json,
        "latency_ms": step.latency_ms,
        "error": step.error,
        "created_at": ts(&step.created_at),
    })
}

/// What a run representation needs besides its own row.
#[derive(Default)]
pub struct RunRelated {
    pub agent_name: String,
    pub memory: Option<RunMemory>,
    pub episode: Option<Episode>,
}

impl RunRelated {
    pub async fn load(pool: &PgPool, run: &Run) -> sqlx::Result<RunRelated> {
        let agent_name: Option<String> = sqlx::query_scalar("SELECT name FROM agents WHERE id = $1")
            .bind(run.agent_id)
            .fetch_optional(pool)
            .await?;
        Ok(RunRelated {
            agent_name: agent_name.unwrap_or_default(),
            memory: RunMemory::for_run(pool, run.id).await?,
            episode: Episode::for_run(pool, run.id).await?,
        })
    }
}

/// The verification summary to show: the one of the memory, else the one of
/// the output, else one derived from the executed steps.
fn stored_verification(run: &Run, related: &RunRelated) -> Option<Value> {
    related
        .memory
        .as_ref()
        .map(|memory| &memory.verification_summary)
        .filter(|summary| truthy(summary))
        .or_else(|| run.output_json.get("verification_summary").filter(|summary| truthy(summary)))
        .cloned()
}

pub fn run_json(run: &Run, related: &RunRelated) -> Value {
    let output = &run.output_json;
    let executed_outputs = normalize_executed_outputs(output.get("executed_outputs").unwrap_or(&Value::Null));
    let verification = stored_verification(run, related).unwrap_or_else(|| verification_from_outputs(&executed_outputs));
    json!({
        "id": run.id,
        "agent": run.agent_id,
        "agent_name": related.agent_name,
        "user": run.user_id,
        "session_id": run.session_id,
        "status": run.status,
        "input_json": run.input_json,
        "output_json": run.output_json,
        "final_text": run.final_text,
        "error": run.error,
        "verification_summary": normalize_verification_summary(&verification, false),
        "replan_count": get_or(output, "replan_count", json!(0)),
        "plan_history": get_or(output, "plan_history", json!([])),
        "executed_outputs": executed_outputs,
        "run_memory": related.memory.as_ref().map(run_memory_json),
        "episode": related.episode.as_ref().map(episode_json),
        "created_at": ts(&run.created_at),
        "started_at": opt_ts(&run.started_at),
        "ended_at": opt_ts(&run.ended_at),
        "enqueued_at": opt_ts(&run.enqueued_at),
    })
}

fn number_or_zero(value: &Value) -> f64 {
    value.as_f64().unwrap_or(0.0)
}

/// A sum of step counters: an integer unless a step carried a fraction.
fn sum_json(total: f64) -> Value {
    if total.fract() == 0.0 && total.abs() < 9e15 {
        json!(total as i64)
    } else {
        json!(total)
    }
}

pub fn trace_json(run: &Run, related: &RunRelated, steps: &[RunStep]) -> Value {
    let output = &run.output_json;
    let executed_outputs = normalize_executed_outputs(output.get("executed_outputs").unwrap_or(&Value::Null));
    let verification = stored_verification(run, related).unwrap_or_else(|| verification_from_outputs(&executed_outputs));
    let tool_steps: Vec<&Value> = executed_outputs.iter().filter(|step| step["type"] == "tool").collect();
    let total_attempts: f64 = tool_steps.iter().map(|step| number_or_zero(&step["attempt_count"])).sum();
    let total_latency: f64 = tool_steps.iter().map(|step| number_or_zero(&step["latency_ms_total"])).sum();
    let trace = json!({
        "goal": get_or(&run.input_json, "goal", json!("")),
        "plan": get_or(output, "plan", json!({})),
        "plan_history": get_or(output, "plan_history", json!([])),
        "replan_count": get_or(output, "replan_count", json!(0)),
        "executed_outputs": executed_outputs,
        "verification_summary": normalize_verification_summary(&verification, true),
        "run_memory": related.memory.as_ref().map(run_memory_json),
        "episode": related.episode.as_ref().map(episode_json),
        "stats": {
            "tool_steps_executed": tool_steps.len(),
            "total_attempts": sum_json(total_attempts),
            "total_latency_ms": sum_json(total_latency),
            "persisted_steps": steps.len(),
        },
    });
    json!({
        "id": run.id,
        "agent": run.agent_id,
        "agent_name": related.agent_name,
        "user": run.user_id,
        "status": run.status,
        "input_json": run.input_json,
        "output_json": run.output_json,
        "final_text": run.final_text,
        "error": run.error,
        "created_at": ts(&run.created_at),
        "started_at": opt_ts(&run.started_at),
        "ended_at": opt_ts(&run.ended_at),
        "steps": steps.iter().map(step_json).collect::<Vec<_>>(),
        "trace": trace,
    })
}

// ── Queries ────────────────────────────────────────────────────────────────

/// `%text%` for LIKE, with its wildcards escaped.
fn contains_pattern(text: &str) -> String {
    let escaped = text.replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_");
    format!("%{escaped}%")
}

async fn list(state: &AppState, user: &User, req: &Req) -> HttpResult {
    let filter = |name: &str| req.query_param(name).unwrap_or("").trim().to_lowercase();
    let mut query: QueryBuilder<Postgres> =
        QueryBuilder::new("SELECT r.* FROM runs r LEFT JOIN run_memories m ON m.run_id = r.id WHERE r.user_id = ");
    query.push_bind(user.id);
    for (param, column) in [
        ("tool", "m.tools_search"),
        ("layer", "m.layers_search"),
        ("analysis_type", "m.analysis_types_search"),
        ("goal_signature", "m.goal_signature"),
    ] {
        let value = filter(param);
        if !value.is_empty() {
            query.push(format!(" AND {column} ILIKE ")).push_bind(contains_pattern(&value));
        }
    }
    for (param, column) in [("verification_status", "m.verification_status"), ("domain", "m.domain")] {
        let value = filter(param);
        if !value.is_empty() {
            query.push(format!(" AND {column} = ")).push_bind(value);
        }
    }
    query.push(" ORDER BY r.id DESC");
    let runs: Vec<Run> = query.build_query_as().fetch_all(state.db()).await?;

    // The related rows of the whole page in three queries.
    let run_ids: Vec<i64> = runs.iter().map(|run| run.id).collect();
    let agent_ids: Vec<i64> = runs.iter().map(|run| run.agent_id).collect();
    let agent_names: HashMap<i64, String> = sqlx::query_as("SELECT id, name FROM agents WHERE id = ANY($1)")
        .bind(&agent_ids)
        .fetch_all(state.db())
        .await?
        .into_iter()
        .collect();
    let mut memories: HashMap<i64, RunMemory> =
        sqlx::query_as::<_, RunMemory>("SELECT * FROM run_memories WHERE run_id = ANY($1)")
            .bind(&run_ids)
            .fetch_all(state.db())
            .await?
            .into_iter()
            .map(|memory| (memory.run_id, memory))
            .collect();
    let mut episodes: HashMap<i64, Episode> =
        sqlx::query_as::<_, Episode>("SELECT * FROM episodes WHERE run_id = ANY($1)")
            .bind(&run_ids)
            .fetch_all(state.db())
            .await?
            .into_iter()
            .map(|episode| (episode.run_id, episode))
            .collect();

    let items: Vec<Value> = runs
        .iter()
        .map(|run| {
            let related = RunRelated {
                agent_name: agent_names.get(&run.agent_id).cloned().unwrap_or_default(),
                memory: memories.remove(&run.id),
                episode: episodes.remove(&run.id),
            };
            run_json(run, &related)
        })
        .collect();
    Ok(resp::ok(&Value::Array(items)))
}

async fn respond_run(state: &AppState, run: &Run, status: StatusCode) -> HttpResult {
    let related = RunRelated::load(state.db(), run).await?;
    Ok(resp::json(status, &run_json(run, &related)))
}

#[derive(Default)]
struct RunInput {
    agent_id: Option<i64>,
    session_id: Option<String>,
    input_json: Option<Value>,
}

/// DRF's PrimaryKeyRelatedField over all the agents.
async fn agent_field(pool: &PgPool, value: &Value) -> Result<Result<i64, String>, Fail> {
    let missing = |shown: String| Ok(Err(format!("Clave primaria \"{shown}\" inválida - objeto no existe.")));
    let incorrect = || {
        Ok(Err(format!(
            "Tipo incorrecto. Se esperaba valor de clave primaria y se recibió {}.",
            py_type_name(value)
        )))
    };
    let id = match value {
        Value::Null => return Ok(Err(NULL.to_string())),
        Value::Number(number) => match number.as_i64() {
            Some(id) => id,
            None => match number.as_f64().filter(|n| n.fract() == 0.0 && n.abs() < 9e15) {
                Some(n) => n as i64,
                None => return missing(py_str(value)),
            },
        },
        Value::String(text) => match text.trim().parse::<i64>() {
            Ok(id) => id,
            Err(_) => return incorrect(),
        },
        _ => return incorrect(),
    };
    let exists: bool = sqlx::query_scalar("SELECT EXISTS (SELECT 1 FROM agents WHERE id = $1)")
        .bind(id)
        .fetch_one(pool)
        .await?;
    if exists {
        Ok(Ok(id))
    } else {
        missing(py_str(value))
    }
}

async fn validate(state: &AppState, data: &Value, partial: bool) -> Result<RunInput, Fail> {
    let data = require_object(data)?;
    let mut errors = FieldErrors::new();
    let mut input = RunInput::default();
    match data.get("agent") {
        None if !partial => add_error(&mut errors, "agent", REQUIRED),
        None => {}
        Some(value) => match agent_field(state.db(), value).await? {
            Ok(id) => input.agent_id = Some(id),
            Err(message) => add_error(&mut errors, "agent", message),
        },
    }
    if let Some(value) = data.get("session_id") {
        match char_field(value, true, Some(64)) {
            Ok(text) => input.session_id = Some(text),
            Err(message) => add_error(&mut errors, "session_id", message),
        }
    }
    if let Some(value) = data.get("input_json") {
        if value.is_null() {
            add_error(&mut errors, "input_json", NULL);
        } else {
            input.input_json = Some(value.clone());
        }
    }
    if errors.is_empty() {
        Ok(input)
    } else {
        Err(Fail(resp::validation_error(errors)))
    }
}

async fn create(state: &AppState, user: &User, req: &Req) -> HttpResult {
    let input = validate(state, &req.data()?, false).await?;
    let agent_id = input.agent_id.unwrap_or_default();
    if fetch_visible_agent(state.db(), user, agent_id).await?.is_none() {
        return Ok(resp::permission_denied(Some("No tienes acceso a este agente.")));
    }
    let run: Run = sqlx::query_as(
        "INSERT INTO runs (agent_id, user_id, input_json, session_id) VALUES ($1, $2, $3, $4) RETURNING *",
    )
    .bind(agent_id)
    .bind(user.id)
    .bind(input.input_json.unwrap_or_else(|| json!({})))
    .bind(input.session_id.unwrap_or_default())
    .fetch_one(state.db())
    .await?;
    respond_run(state, &run, StatusCode::CREATED).await
}

async fn update(state: &AppState, req: &Req, run: Run, partial: bool) -> HttpResult {
    let input = validate(state, &req.data()?, partial).await?;
    let updated: Run =
        sqlx::query_as("UPDATE runs SET agent_id = $1, session_id = $2, input_json = $3 WHERE id = $4 RETURNING *")
            .bind(input.agent_id.unwrap_or(run.agent_id))
            .bind(input.session_id.unwrap_or(run.session_id))
            .bind(input.input_json.unwrap_or(run.input_json))
            .bind(run.id)
            .fetch_one(state.db())
            .await?;
    respond_run(state, &updated, StatusCode::OK).await
}

/// The run with that id, if it belongs to the user. Runs of other users do
/// not exist for this one.
async fn get_object(state: &AppState, user: &User, pk: &str) -> Result<Run, Fail> {
    sqlx::query_as("SELECT * FROM runs WHERE id = $1 AND user_id = $2")
        .bind(parse_pk(pk)?)
        .bind(user.id)
        .fetch_optional(state.db())
        .await?
        .ok_or_else(|| Fail(resp::object_not_found(Some("Run"))))
}

// ── Views ──────────────────────────────────────────────────────────────────

/// `/api/runs/`
pub async fn collection(State(state): State<AppState>, req: Req) -> HttpResult {
    const ALLOW: &str = "GET, POST, HEAD, OPTIONS";
    let user = require_user(&state, &req.headers).await?;
    match req.method {
        Method::GET | Method::HEAD => list(&state, &user, &req).await,
        Method::POST => create(&state, &user, &req).await,
        Method::OPTIONS => Ok(options_response("Run List", ALLOW)),
        _ => Ok(resp::method_not_allowed(&req.method, ALLOW)),
    }
}

/// `/api/runs/{id}/`
pub async fn item(State(state): State<AppState>, Path(pk): Path<String>, req: Req) -> HttpResult {
    const ALLOW: &str = "GET, PUT, PATCH, DELETE, HEAD, OPTIONS";
    let user = require_user(&state, &req.headers).await?;
    match req.method {
        Method::GET | Method::HEAD | Method::PUT | Method::PATCH | Method::DELETE => {}
        Method::OPTIONS => return Ok(options_response("Run Instance", ALLOW)),
        _ => return Ok(resp::method_not_allowed(&req.method, ALLOW)),
    }
    let run = get_object(&state, &user, &pk).await?;
    match req.method {
        Method::PUT => update(&state, &req, run, false).await,
        Method::PATCH => update(&state, &req, run, true).await,
        Method::DELETE => {
            sqlx::query("DELETE FROM runs WHERE id = $1").bind(run.id).execute(state.db()).await?;
            Ok(no_content())
        }
        _ => respond_run(&state, &run, StatusCode::OK).await,
    }
}

/// Common start of the extra actions of a run: user, method and object.
async fn action(
    state: &AppState,
    req: &Req,
    pk: &str,
    method: Method,
    name: &str,
) -> Result<Result<(User, Run), axum::response::Response>, Fail> {
    let allow = format!("{method}, OPTIONS");
    let user = require_user(state, &req.headers).await?;
    if req.method == Method::OPTIONS {
        return Ok(Err(options_response(name, &allow)));
    }
    let matches = req.method == method || (method == Method::GET && req.method == Method::HEAD);
    if !matches {
        return Ok(Err(resp::method_not_allowed(&req.method, &allow)));
    }
    let run = get_object(state, &user, pk).await?;
    Ok(Ok((user, run)))
}

fn truthy_flag(value: &str) -> bool {
    matches!(value.trim().to_lowercase().as_str(), "1" | "true" | "yes" | "on")
}

/// `POST /api/runs/{id}/execute/`: executes the run and returns it when it
/// ends. With `?async=true` (or `{"async": true}`) it answers 202 at once and
/// the run goes on in the background; `progress/` tells how it advances.
pub async fn execute(State(state): State<AppState>, Path(pk): Path<String>, req: Req) -> HttpResult {
    let (_user, run) = match action(&state, &req, &pk, Method::POST, "Execute").await? {
        Ok(found) => found,
        Err(response) => return Ok(response),
    };
    let already = || resp::error(StatusCode::CONFLICT, "The run is already executing.");

    let body = req.data()?;
    let background = match req.query_param("async") {
        Some(value) => truthy_flag(value),
        None => body.get("async").map(|value| truthy_flag(&py_str(value))).unwrap_or(false),
    };
    if background {
        return match state.engine.start_background_run(&state.app, run.id).await? {
            Launch::Busy => Ok(resp::error(
                StatusCode::TOO_MANY_REQUESTS,
                "Too many runs are executing. Try again in a few seconds.",
            )),
            Launch::AlreadyRunning => Ok(already()),
            Launch::Started | Launch::Queued => {
                let run = Run::get(state.db(), run.id).await?.unwrap_or(run);
                respond_run(&state, &run, StatusCode::ACCEPTED).await
            }
        };
    }

    if !state.engine.claim_run(&state.app, run.id).await? {
        return Ok(already());
    }
    // In its own task: a client that disconnects drops this handler, and the
    // run must go on to the end anyway.
    let engine = Arc::clone(&state.engine);
    let ctx = state.ctx();
    let run_id = run.id;
    let finished = tokio::spawn(async move { engine.execute_run(&ctx, run_id).await })
        .await
        .map_err(|err| anyhow::anyhow!("the run task failed: {err}"))??;
    respond_run(&state, &finished, StatusCode::OK).await
}

/// `GET /api/runs/{id}/progress/?after=<idx>`: status of the run and the
/// steps recorded after `after`, without their inputs and outputs.
pub async fn progress(State(state): State<AppState>, Path(pk): Path<String>, req: Req) -> HttpResult {
    let (_user, run) = match action(&state, &req, &pk, Method::GET, "Progress").await? {
        Ok(found) => found,
        Err(response) => return Ok(response),
    };
    let after = req.query_param("after").and_then(|raw| raw.trim().parse::<i64>().ok()).unwrap_or(0).max(0);
    let rows: Vec<RunStep> = sqlx::query_as("SELECT * FROM run_steps WHERE run_id = $1 AND idx > $2 ORDER BY idx")
        .bind(run.id)
        .bind(after.min(i32::MAX as i64) as i32)
        .fetch_all(state.db())
        .await?;
    let steps: Vec<Value> = rows
        .iter()
        .map(|step| {
            let output = &step.output_json;
            let ok = output.get("ok").map(truthy).unwrap_or(true) && step.error.is_empty();
            json!({
                "idx": step.idx,
                "kind": step.kind,
                "name": step.name,
                "ok": ok,
                "reused": output.get("reused").map(truthy).unwrap_or(false),
                "latency_ms": step.latency_ms,
                "error": step.error,
                "created_at": ts(&step.created_at),
            })
        })
        .collect();
    let done = matches!(run.status.as_str(), "succeeded" | "failed");
    Ok(resp::ok(&json!({
        "id": run.id,
        "status": run.status,
        "done": done,
        "error": run.error,
        "final_text": if done { run.final_text.as_str() } else { "" },
        "last_idx": rows.last().map(|step| step.idx as i64).unwrap_or(after),
        "steps": steps,
    })))
}

/// `GET /api/runs/{id}/steps/`
pub async fn steps(State(state): State<AppState>, Path(pk): Path<String>, req: Req) -> HttpResult {
    let (_user, run) = match action(&state, &req, &pk, Method::GET, "Steps").await? {
        Ok(found) => found,
        Err(response) => return Ok(response),
    };
    let rows = RunStep::for_run(state.db(), run.id).await?;
    Ok(resp::ok(&Value::Array(rows.iter().map(step_json).collect())))
}

/// `GET /api/runs/{id}/trace/`
pub async fn trace(State(state): State<AppState>, Path(pk): Path<String>, req: Req) -> HttpResult {
    let (_user, run) = match action(&state, &req, &pk, Method::GET, "Trace").await? {
        Ok(found) => found,
        Err(response) => return Ok(response),
    };
    let related = RunRelated::load(state.db(), &run).await?;
    let rows = RunStep::for_run(state.db(), run.id).await?;
    Ok(resp::ok(&trace_json(&run, &related, &rows)))
}

/// `GET /api/runs/{id}/geojson/`: FeatureCollection with what the run
/// highlights on the map. The query is built by the backend from the
/// selection of the run (layer + ids); no SQL written by the LLM is run.
pub async fn geojson(State(state): State<AppState>, Path(pk): Path<String>, req: Req) -> HttpResult {
    let (_user, run) = match action(&state, &req, &pk, Method::GET, "Geojson").await? {
        Ok(found) => found,
        Err(response) => return Ok(response),
    };
    let agent = Agent::get(state.db(), run.agent_id)
        .await?
        .ok_or_else(|| anyhow::anyhow!("run {} has no agent", run.id))?;
    let selection = selection_for_run(&run, &agent);
    let limit = state.settings().final_geojson_limit;
    let catalog = agent.layers().to_vec();
    // GIS context of the agent: its own connection and schema.
    let ctx = state.ctx().with_agent(Arc::new(agent));
    let (features, truncated) = selection_to_features(&ctx, &selection, &catalog, limit).await?;
    let total = features.len();
    Ok(resp::ok(&json!({
        "type": "FeatureCollection",
        "features": features,
        "run_id": run.id,
        "total": total,
        "truncated": truncated,
    })))
}

/// The rating of the user becomes the success of the episode, and the
/// success rate of its pattern is recomputed, so the hints improve.
async fn apply_feedback_to_episode(pool: &PgPool, run_id: i64, rating: i64) -> sqlx::Result<()> {
    let episode: Option<Episode> =
        sqlx::query_as("UPDATE episodes SET success = $1, updated_at = now() WHERE run_id = $2 RETURNING *")
            .bind(rating == 1)
            .bind(run_id)
            .fetch_optional(pool)
            .await?;
    let Some(episode) = episode else { return Ok(()) };
    let (sample_size, success_count): (i64, i64) = sqlx::query_as(
        "SELECT count(*), count(*) FILTER (WHERE success) FROM episodes \
         WHERE goal_signature = $1 AND domain = $2 AND tool_sequence_signature = $3",
    )
    .bind(&episode.goal_signature)
    .bind(&episode.domain)
    .bind(&episode.tool_sequence_signature)
    .fetch_one(pool)
    .await?;
    let success_rate = if sample_size > 0 { success_count as f64 / sample_size as f64 } else { 0.0 };
    sqlx::query(
        "UPDATE episode_patterns SET sample_size = $1, success_count = $2, failure_count = $3, success_rate = $4 \
         WHERE goal_signature = $5 AND domain = $6 AND tool_sequence_signature = $7",
    )
    .bind(sample_size as i32)
    .bind(success_count as i32)
    .bind((sample_size - success_count) as i32)
    .bind(success_rate)
    .bind(&episode.goal_signature)
    .bind(&episode.domain)
    .bind(&episode.tool_sequence_signature)
    .execute(pool)
    .await?;
    Ok(())
}

/// `POST /api/runs/{id}/feedback/` with `{"rating": 1 | -1, "comment": "..."}`.
pub async fn feedback(State(state): State<AppState>, Path(pk): Path<String>, req: Req) -> HttpResult {
    let (user, run) = match action(&state, &req, &pk, Method::POST, "Feedback").await? {
        Ok(found) => found,
        Err(response) => return Ok(response),
    };
    let data = req.data()?;
    let raw_rating = data.get("rating").cloned().unwrap_or(Value::Null);
    // As Python's `rating in (1, -1)`: 1.0 and true count as 1.
    let rating = match &raw_rating {
        Value::Bool(true) => Some(1),
        Value::Number(number) if number.as_f64() == Some(1.0) => Some(1),
        Value::Number(number) if number.as_f64() == Some(-1.0) => Some(-1),
        _ => None,
    };
    let Some(rating) = rating else {
        return Ok(resp::error(StatusCode::BAD_REQUEST, "rating must be 1 or -1"));
    };
    let comment = data.get("comment").and_then(Value::as_str).unwrap_or("").trim().to_string();

    sqlx::query(
        "INSERT INTO run_feedback (run_id, user_id, rating, comment) VALUES ($1, $2, $3, $4) \
         ON CONFLICT (run_id) DO UPDATE SET user_id = EXCLUDED.user_id, rating = EXCLUDED.rating, \
         comment = EXCLUDED.comment, updated_at = now()",
    )
    .bind(run.id)
    .bind(user.id)
    .bind(rating as i16)
    .bind(&comment)
    .execute(state.db())
    .await?;
    apply_feedback_to_episode(state.db(), run.id, rating).await?;

    Ok(resp::ok(&json!({"run": run.id, "rating": raw_rating, "comment": comment})))
}

/// `int(value)` of a JSON value, for ids that arrive in request bodies.
pub(crate) fn json_id(value: Option<&Value>) -> Option<i64> {
    value.filter(|value| !value.is_boolean()).and_then(as_i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn executed_outputs_get_the_contract_defaults() {
        let steps = normalize_executed_outputs(&json!([
            {"id": "s1", "type": "tool", "name": "spatial.query_layer", "ok": true},
            {"id": "s2", "type": "tool", "name": "x", "ok": false, "data": null, "hypothesis": "h",
             "success_criteria": {"path": "data.count"}, "verification": {"status": "refuted", "observed": 3}},
        ]));
        assert_eq!(steps[0]["attempt_count"], 0);
        assert_eq!(steps[0]["depends_on"], json!([]));
        assert_eq!(steps[0]["resolved_args"], json!({}));
        assert_eq!(steps[0]["required"], true);
        assert_eq!(steps[0]["data"], json!({}));
        assert_eq!(steps[0]["verification"]["status"], "not_evaluated");
        assert_eq!(steps[0]["verification"]["reason"], "");
        // A key that is present keeps its value, even null.
        assert_eq!(steps[1]["data"], Value::Null);
        assert_eq!(steps[1]["verification"]["hypothesis"], "h");
        assert_eq!(steps[1]["verification"]["criteria"], json!({"path": "data.count"}));
        assert_eq!(steps[1]["verification"]["observed"], 3);
        let keys: Vec<&String> = steps[0].as_object().unwrap().keys().collect();
        assert_eq!(keys[..5], ["id", "type", "name", "ok", "data"]);
    }

    #[test]
    fn verification_summary_is_normalized() {
        let summary = normalize_verification_summary(
            &json!({"verified": [{"id": "s1"}], "counts": {"verified": 7, "refuted": 2}}),
            false,
        );
        assert_eq!(summary["counts"], json!({"verified": 1, "refuted": 0, "inconclusive": 0, "not_evaluated": 0}));
        assert_eq!(summary["refuted"], json!([]));

        let empty = normalize_verification_summary(&Value::Null, false);
        assert_eq!(empty, empty_verification_summary());
        let placeholder = normalize_verification_summary(&json!({}), true);
        assert_eq!(placeholder["counts"]["not_evaluated"], 1);
        assert_eq!(placeholder["not_evaluated"][0], empty_verification_item());
    }

    #[test]
    fn summary_is_derived_from_the_tool_steps() {
        let outputs = normalize_executed_outputs(&json!([
            {"id": "s1", "type": "tool", "name": "a", "ok": true, "verification": {"status": "verified"}},
            {"id": "s2", "type": "tool", "name": "b", "ok": true, "verification": {"status": "weird"}},
            {"id": "s3", "type": "final"},
        ]));
        let summary = normalize_verification_summary(&verification_from_outputs(&outputs), false);
        assert_eq!(summary["counts"], json!({"verified": 1, "refuted": 0, "inconclusive": 0, "not_evaluated": 1}));
        assert_eq!(summary["verified"][0]["tool"], "a");
        assert_eq!(summary["not_evaluated"][0]["id"], "s2");
    }

    #[test]
    fn like_wildcards_are_escaped() {
        assert_eq!(contains_pattern("demo_lines"), "%demo\\_lines%");
        assert_eq!(contains_pattern("50%"), "%50\\%%");
    }
}
