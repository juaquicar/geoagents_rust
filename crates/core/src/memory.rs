//! Run memory and episodes. Port of agents_core/memory.py.
//!
//! From a finished run it derives its operational memory (`run_memories`),
//! a reusable episode (`episodes`) and the aggregate of similar episodes
//! (`episode_patterns`).

use std::collections::HashSet;

use anyhow::{anyhow, Result};
use chrono::{SecondsFormat, Timelike};
use geoagents_common::models::{Agent, Run};
use geoagents_common::util::{truncate_chars, truthy};
use geoagents_common::Ctx;
use geoagents_llm::heuristics::{
    build_goal_signature, classify_goal_domain, infer_analysis_types, infer_layers, normalize_goal,
    recommend_strategy, tool_sequence_signature,
};
use serde_json::{json, Map, Value};

static NULL: Value = Value::Null;

const STATUSES: [&str; 4] = ["verified", "refuted", "inconclusive", "not_evaluated"];

fn get<'a>(value: &'a Value, key: &str) -> &'a Value {
    value.get(key).unwrap_or(&NULL)
}

fn list(value: &Value) -> &[Value] {
    value.as_array().map(Vec::as_slice).unwrap_or(&[])
}

fn or_default(value: &Value, default: Value) -> Value {
    if truthy(value) {
        value.clone()
    } else {
        default
    }
}

fn is_tool(item: &Value) -> bool {
    get(item, "type").as_str() == Some("tool")
}

/// Trimmed, non-empty and without repeats, in order of appearance.
fn dedupe_strings<S: AsRef<str>>(values: &[S]) -> Vec<String> {
    let mut seen = HashSet::new();
    values
        .iter()
        .map(|value| value.as_ref().trim().to_string())
        .filter(|text| !text.is_empty() && seen.insert(text.clone()))
        .collect()
}

/// Lowercased words to filter the runs by (`... ILIKE`).
fn search_blob(values: &[String]) -> String {
    let lowered: Vec<String> = values.iter().map(|value| value.to_lowercase()).collect();
    dedupe_strings(&lowered).join(" ")
}

fn extract_tool_sequence(executed_outputs: &[Value]) -> Vec<String> {
    executed_outputs
        .iter()
        .filter(|item| is_tool(item))
        .filter_map(|item| get(item, "name").as_str().filter(|name| !name.is_empty()))
        .map(|name| name.trim().to_string())
        .collect()
}

/// The summary stored by the runner or, without one, a basic one computed
/// from the executed steps.
fn verification_summary(output: &Value) -> Value {
    let summary = get(output, "verification_summary");
    if truthy(summary) {
        return summary.clone();
    }

    let mut groups: Vec<Vec<Value>> = vec![Vec::new(); STATUSES.len()];
    for step in list(get(output, "executed_outputs")).iter().filter(|step| is_tool(step)) {
        let verification = get(step, "verification");
        let status = get(verification, "status").as_str().unwrap_or("");
        let position = STATUSES.iter().position(|s| *s == status).unwrap_or(STATUSES.len() - 1);
        groups[position].push(json!({
            "id": get(step, "id"),
            "tool": get(step, "name"),
            "reason": verification.get("reason").cloned().unwrap_or_else(|| json!("")),
            "observed": get(verification, "observed"),
        }));
    }

    let mut out = Map::new();
    let mut counts = Map::new();
    for (status, items) in STATUSES.iter().zip(groups) {
        counts.insert(status.to_string(), json!(items.len()));
        out.insert(status.to_string(), Value::Array(items));
    }
    out.insert("counts".into(), Value::Object(counts));
    Value::Object(out)
}

fn count(summary: &Value, key: &str) -> bool {
    truthy(get(get(summary, "counts"), key))
}

fn verification_status(summary: &Value) -> &'static str {
    ["refuted", "inconclusive", "verified"].into_iter().find(|key| count(summary, key)).unwrap_or("not_evaluated")
}

fn extract_errors(run: &Run, executed_outputs: &[Value]) -> Vec<String> {
    let mut errors = Vec::new();
    if !run.error.is_empty() {
        errors.push(run.error.clone());
    }
    let mut push = |value: &Value| {
        if let Some(error) = value.as_str().filter(|error| !error.is_empty()) {
            errors.push(error.to_string());
        }
    };
    for item in executed_outputs {
        push(get(item, "error"));
        for attempt in list(get(item, "attempts")) {
            push(get(attempt, "error"));
        }
    }
    dedupe_strings(&errors)
}

fn extract_failure_modes(errors: &[String], summary: &Value) -> Vec<String> {
    let mut failure_modes: Vec<&str> = Vec::new();
    let lowered = errors.iter().map(|error| error.to_lowercase()).collect::<Vec<_>>().join(" ");

    if lowered.contains("timeout") {
        failure_modes.push("timeout");
    }
    if lowered.contains("not allowed") {
        failure_modes.push("tool_not_allowed");
    }
    if lowered.contains("depends on unavailable") || lowered.contains("references unavailable") {
        failure_modes.push("dependency_resolution");
    }
    if count(summary, "refuted") {
        failure_modes.push("verification_refuted");
    }
    if count(summary, "inconclusive") {
        failure_modes.push("verification_inconclusive");
    }
    if !errors.is_empty() && failure_modes.is_empty() {
        failure_modes.push("execution_error");
    }

    dedupe_strings(&failure_modes)
}

fn extract_replans(plan_history: &[Value]) -> Vec<Value> {
    plan_history.iter().filter(|item| get(item, "label").as_str() != Some("initial")).cloned().collect()
}

/// `len(value or [])`.
fn py_len(value: &Value) -> usize {
    match value {
        Value::Array(items) => items.len(),
        Value::Object(map) => map.len(),
        Value::String(s) => s.chars().count(),
        _ => 0,
    }
}

/// What each tool returned, without the data itself.
fn summarize_structured_results(executed_outputs: &[Value]) -> Value {
    let mut tool_results = Vec::new();
    let mut successful = 0;
    for item in executed_outputs.iter().filter(|item| is_tool(item)) {
        let data = get(item, "data").as_object();
        let mut data_keys: Vec<&String> = data.map(|data| data.keys().collect()).unwrap_or_default();
        data_keys.sort();
        let field = |key: &str| data.and_then(|data| data.get(key)).unwrap_or(&NULL);
        if truthy(get(item, "ok")) {
            successful += 1;
        }
        tool_results.push(json!({
            "id": get(item, "id"),
            "tool": get(item, "name"),
            "ok": get(item, "ok"),
            "data_keys": data_keys,
            "feature_count": py_len(field("features")),
            "count_total": field("count_total"),
            "path_found": field("path_found"),
            "resolved_args": or_default(get(item, "resolved_args"), json!({})),
            "verification": or_default(get(item, "verification"), json!({})),
        }));
    }

    let tool_count = tool_results.len();
    json!({
        "tool_results": tool_results,
        "tool_count": tool_count,
        "successful_tools": successful,
        "failed_tools": tool_count - successful,
    })
}

/// `datetime.isoformat()` of a UTC timestamp.
fn isoformat(ts: &chrono::DateTime<chrono::Utc>) -> String {
    let format = if ts.nanosecond() / 1000 == 0 { SecondsFormat::Secs } else { SecondsFormat::Micros };
    ts.to_rfc3339_opts(format, false)
}

/// Derives and stores RunMemory, Episode and EpisodePattern from a finished run.
pub async fn persist_run_intelligence(ctx: &Ctx, run_id: i64) -> Result<()> {
    let run = Run::get(ctx.db(), run_id).await?.ok_or_else(|| anyhow!("Run {run_id} does not exist"))?;
    let allowlist = match &ctx.agent {
        Some(agent) if agent.id == run.agent_id => agent.allowlist(),
        _ => Agent::get(ctx.db(), run.agent_id).await?.map(|agent| agent.allowlist()).unwrap_or_default(),
    };

    let payload = &run.input_json;
    let output = &run.output_json;
    let goal = get(payload, "goal").as_str().unwrap_or("");
    let plan = or_default(get(output, "plan"), json!({}));
    let plan_history = or_default(get(output, "plan_history"), json!([]));
    let executed_outputs = list(get(output, "executed_outputs"));

    let normalized_goal = normalize_goal(goal);
    // The signatures are keys of the patterns: cut to the size of their
    // columns here, so that every table gets the same value.
    let goal_signature = truncate_chars(&build_goal_signature(goal), 255);
    let tool_sequence = extract_tool_sequence(executed_outputs);
    let tools_used = dedupe_strings(&tool_sequence);
    let domain = classify_goal_domain(goal, &tool_sequence);
    let analysis_types = infer_analysis_types(goal, Some(&plan), &tools_used);
    let layers = infer_layers(Some(&plan), executed_outputs);
    let summary = verification_summary(output);
    let status = verification_status(&summary);
    let errors = extract_errors(&run, executed_outputs);
    let failure_modes = extract_failure_modes(&errors, &summary);
    let replans = extract_replans(list(&plan_history));
    let structured_results = summarize_structured_results(executed_outputs);
    let replan_count = output.get("replan_count").cloned().unwrap_or_else(|| json!(0));
    let outcome = json!({
        "status": run.status,
        "ok": output.get("ok").map(truthy).unwrap_or(run.status == "succeeded"),
        "final_text": run.final_text,
        "replan_count": replan_count,
        "tool_steps_executed": get(&structured_results, "tool_count"),
        "ended_at": run.ended_at.as_ref().map(isoformat),
    });

    let tool_signature = truncate_chars(&tool_sequence_signature(&tool_sequence), 255);
    let recommended_strategy = recommend_strategy(goal, &tools_used, Some(&summary), &errors, &allowlist);
    let failure_mode = truncate_chars(failure_modes.first().map(String::as_str).unwrap_or(""), 255);
    let success = run.status == "succeeded" && status != "refuted";

    let mut tx = ctx.db().begin().await?;

    sqlx::query(
        "INSERT INTO run_memories (run_id, normalized_goal, goal_signature, domain, analysis_types, \
         analysis_types_search, layers, layers_search, tools_used, tools_search, \
         tool_sequence_signature, final_plan, plan_history, structured_results, \
         verification_summary, verification_status, outcome, errors, failure_modes, \
         failure_modes_search, replans) \
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18, $19, $20, $21) \
         ON CONFLICT (run_id) DO UPDATE SET \
         normalized_goal = EXCLUDED.normalized_goal, goal_signature = EXCLUDED.goal_signature, \
         domain = EXCLUDED.domain, analysis_types = EXCLUDED.analysis_types, \
         analysis_types_search = EXCLUDED.analysis_types_search, layers = EXCLUDED.layers, \
         layers_search = EXCLUDED.layers_search, tools_used = EXCLUDED.tools_used, \
         tools_search = EXCLUDED.tools_search, \
         tool_sequence_signature = EXCLUDED.tool_sequence_signature, \
         final_plan = EXCLUDED.final_plan, plan_history = EXCLUDED.plan_history, \
         structured_results = EXCLUDED.structured_results, \
         verification_summary = EXCLUDED.verification_summary, \
         verification_status = EXCLUDED.verification_status, outcome = EXCLUDED.outcome, \
         errors = EXCLUDED.errors, failure_modes = EXCLUDED.failure_modes, \
         failure_modes_search = EXCLUDED.failure_modes_search, replans = EXCLUDED.replans, \
         updated_at = now()",
    )
    .bind(run_id)
    .bind(&normalized_goal)
    .bind(&goal_signature)
    .bind(domain)
    .bind(json!(analysis_types))
    .bind(search_blob(&analysis_types))
    .bind(json!(layers))
    .bind(search_blob(&layers))
    .bind(json!(tools_used))
    .bind(search_blob(&tools_used))
    .bind(&tool_signature)
    .bind(&plan)
    .bind(&plan_history)
    .bind(&structured_results)
    .bind(&summary)
    .bind(status)
    .bind(&outcome)
    .bind(json!(errors))
    .bind(json!(failure_modes))
    .bind(search_blob(&failure_modes))
    .bind(json!(replans))
    .execute(&mut *tx)
    .await?;

    sqlx::query(
        "INSERT INTO episodes (run_id, normalized_goal, goal_signature, domain, analysis_types, \
         tools_used, tool_sequence, tool_sequence_signature, outcome_status, verification_status, \
         success, failure_mode, failure_modes, recommended_strategy, verification_summary, \
         evidence, replan_count) \
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17) \
         ON CONFLICT (run_id) DO UPDATE SET \
         normalized_goal = EXCLUDED.normalized_goal, goal_signature = EXCLUDED.goal_signature, \
         domain = EXCLUDED.domain, analysis_types = EXCLUDED.analysis_types, \
         tools_used = EXCLUDED.tools_used, tool_sequence = EXCLUDED.tool_sequence, \
         tool_sequence_signature = EXCLUDED.tool_sequence_signature, \
         outcome_status = EXCLUDED.outcome_status, \
         verification_status = EXCLUDED.verification_status, success = EXCLUDED.success, \
         failure_mode = EXCLUDED.failure_mode, failure_modes = EXCLUDED.failure_modes, \
         recommended_strategy = EXCLUDED.recommended_strategy, \
         verification_summary = EXCLUDED.verification_summary, evidence = EXCLUDED.evidence, \
         replan_count = EXCLUDED.replan_count, updated_at = now()",
    )
    .bind(run_id)
    .bind(&normalized_goal)
    .bind(&goal_signature)
    .bind(domain)
    .bind(json!(analysis_types))
    .bind(json!(tools_used))
    .bind(json!(tool_sequence))
    .bind(&tool_signature)
    .bind(&run.status)
    .bind(status)
    .bind(success)
    .bind(&failure_mode)
    .bind(json!(failure_modes))
    .bind(&recommended_strategy)
    .bind(&summary)
    .bind(&structured_results)
    .bind(geoagents_common::util::as_i64(&replan_count).unwrap_or(0) as i32)
    .execute(&mut *tx)
    .await?;

    // The pattern is the aggregate of the episodes with the same goal,
    // domain and tool sequence, this one included.
    let (sample_size, success_count): (i64, i64) = sqlx::query_as(
        "SELECT count(*), count(*) FILTER (WHERE success) FROM episodes \
         WHERE goal_signature = $1 AND domain = $2 AND tool_sequence_signature = $3",
    )
    .bind(&goal_signature)
    .bind(domain)
    .bind(&tool_signature)
    .fetch_one(&mut *tx)
    .await?;
    let success_rate = if sample_size > 0 { success_count as f64 / sample_size as f64 } else { 0.0 };

    sqlx::query(
        "INSERT INTO episode_patterns (goal_signature, domain, tool_sequence_signature, \
         tool_sequence, sample_size, success_count, failure_count, success_rate, \
         last_outcome_status, last_failure_mode, recommended_strategy) \
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11) \
         ON CONFLICT (goal_signature, domain, tool_sequence_signature) DO UPDATE SET \
         tool_sequence = EXCLUDED.tool_sequence, sample_size = EXCLUDED.sample_size, \
         success_count = EXCLUDED.success_count, failure_count = EXCLUDED.failure_count, \
         success_rate = EXCLUDED.success_rate, \
         last_outcome_status = EXCLUDED.last_outcome_status, \
         last_failure_mode = EXCLUDED.last_failure_mode, \
         recommended_strategy = EXCLUDED.recommended_strategy, updated_at = now()",
    )
    .bind(&goal_signature)
    .bind(domain)
    .bind(&tool_signature)
    .bind(json!(tools_used))
    .bind(sample_size as i32)
    .bind(success_count as i32)
    .bind((sample_size - success_count) as i32)
    .bind(success_rate)
    .bind(&run.status)
    .bind(&failure_mode)
    .bind(&recommended_strategy)
    .execute(&mut *tx)
    .await?;

    tx.commit().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedupes_and_builds_search_blobs() {
        assert_eq!(dedupe_strings(&[" a ", "b", "a", "", "  "]), vec!["a", "b"]);
        assert_eq!(search_blob(&["Spatial.Nearby".into(), "spatial.nearby".into(), "x".into()]), "spatial.nearby x");
    }

    #[test]
    fn tool_sequence_keeps_repeats_and_tools_used_does_not() {
        let outputs = [
            json!({"type": "tool", "name": " spatial.nearby "}),
            json!({"type": "tool", "name": "spatial.query_layer"}),
            json!({"type": "tool", "name": "spatial.nearby"}),
            json!({"type": "tool", "name": ""}),
            json!({"type": "final", "name": "x"}),
        ];
        let sequence = extract_tool_sequence(&outputs);
        assert_eq!(sequence, vec!["spatial.nearby", "spatial.query_layer", "spatial.nearby"]);
        assert_eq!(dedupe_strings(&sequence), vec!["spatial.nearby", "spatial.query_layer"]);
    }

    #[test]
    fn verification_summary_is_taken_or_computed() {
        let stored = json!({"verification_summary": {"counts": {"refuted": 1}}});
        assert_eq!(verification_summary(&stored), json!({"counts": {"refuted": 1}}));
        assert_eq!(verification_status(&verification_summary(&stored)), "refuted");

        let computed = verification_summary(&json!({"executed_outputs": [
            {"id": "s1", "type": "tool", "name": "t", "verification": {"status": "verified", "reason": "r", "observed": 1}},
            {"id": "s2", "type": "tool", "name": "u", "verification": {"status": "weird"}},
            {"id": "s3", "type": "tool", "name": "v"},
            {"type": "final"},
        ]}));
        assert_eq!(computed["counts"], json!({"verified": 1, "refuted": 0, "inconclusive": 0, "not_evaluated": 2}));
        assert_eq!(computed["verified"], json!([{"id": "s1", "tool": "t", "reason": "r", "observed": 1}]));
        assert_eq!(verification_status(&computed), "verified");
        assert_eq!(verification_status(&json!({})), "not_evaluated");
        assert_eq!(verification_status(&json!({"counts": {"inconclusive": 2, "verified": 1}})), "inconclusive");
    }

    #[test]
    fn failure_modes_come_from_errors_and_verification() {
        let none = json!({});
        let modes = |errors: &[&str], summary: &Value| {
            extract_failure_modes(&errors.iter().map(|e| e.to_string()).collect::<Vec<_>>(), summary)
        };
        assert!(modes(&[], &none).is_empty());
        assert_eq!(modes(&["boom"], &none), vec!["execution_error"]);
        assert_eq!(modes(&["step Timeout exceeded: 1s"], &none), vec!["timeout"]);
        assert_eq!(modes(&["tool not allowed: x"], &none), vec!["tool_not_allowed"]);
        assert_eq!(
            modes(&["Step s2 depends on unavailable steps: ['s1']"], &none),
            vec!["dependency_resolution"]
        );
        assert_eq!(
            modes(&["timeout"], &json!({"counts": {"refuted": 1, "inconclusive": 1}})),
            vec!["timeout", "verification_refuted", "verification_inconclusive"]
        );
    }

    #[test]
    fn structured_results_describe_the_data_without_carrying_it() {
        let results = summarize_structured_results(&[
            json!({"id": "s1", "type": "tool", "name": "t", "ok": true,
                   "data": {"z": 1, "features": [1, 2], "count_total": 9, "path_found": false},
                   "resolved_args": {"layer": "a"}, "verification": {"status": "verified"}}),
            json!({"id": "s2", "type": "tool", "name": "u", "ok": false, "data": {}}),
            json!({"type": "final"}),
        ]);
        assert_eq!(results["tool_count"], 2);
        assert_eq!(results["successful_tools"], 1);
        assert_eq!(results["failed_tools"], 1);
        assert_eq!(
            results["tool_results"][0],
            json!({"id": "s1", "tool": "t", "ok": true,
                   "data_keys": ["count_total", "features", "path_found", "z"],
                   "feature_count": 2, "count_total": 9, "path_found": false,
                   "resolved_args": {"layer": "a"}, "verification": {"status": "verified"}})
        );
        assert_eq!(results["tool_results"][1]["count_total"], Value::Null);
    }

    #[test]
    fn isoformat_matches_python() {
        use chrono::TimeZone;
        let ts = chrono::Utc.with_ymd_and_hms(2026, 1, 2, 3, 4, 5).unwrap();
        assert_eq!(isoformat(&ts), "2026-01-02T03:04:05+00:00");
        let ts = ts + chrono::Duration::microseconds(1500);
        assert_eq!(isoformat(&ts), "2026-01-02T03:04:05.001500+00:00");
    }
}
