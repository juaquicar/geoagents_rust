//! Hints for the planner: domain, suggested tools and patterns of past runs.

use geoagents_common::models::{Agent, EpisodePattern};
use geoagents_common::util::num;
use geoagents_common::Ctx;
use serde_json::{json, Value};

use super::classification::classify_goal_domain;
use super::replan::select_fallback_tools;
use super::selection::select_initial_tools;
use super::text::build_goal_signature;

const MAX_PATTERNS: i64 = 3;

/// Patterns with the exact goal signature first (high confidence), then the
/// best of the same domain up to three.
async fn pattern_hints(ctx: &Ctx, signature: &str, domain: &str) -> sqlx::Result<Vec<EpisodePattern>> {
    let mut patterns: Vec<EpisodePattern> = sqlx::query_as(
        "SELECT * FROM episode_patterns WHERE goal_signature = $1 \
         ORDER BY success_rate DESC, sample_size DESC LIMIT $2",
    )
    .bind(signature)
    .bind(MAX_PATTERNS)
    .fetch_all(ctx.db())
    .await?;

    if (patterns.len() as i64) < MAX_PATTERNS {
        let seen: Vec<i64> = patterns.iter().map(|pattern| pattern.id).collect();
        let fill: Vec<EpisodePattern> = sqlx::query_as(
            "SELECT * FROM episode_patterns WHERE domain = $1 AND NOT (id = ANY($2)) \
             ORDER BY success_rate DESC, sample_size DESC LIMIT $3",
        )
        .bind(domain)
        .bind(&seen)
        .bind(MAX_PATTERNS - patterns.len() as i64)
        .fetch_all(ctx.db())
        .await?;
        patterns.extend(fill);
    }
    Ok(patterns)
}

/// `{goal_signature, domain, initial_tools, fallback_tools, pattern_hints}`
/// for the goal of `payload` and the tools of the agent. A database error
/// only leaves the pattern hints empty.
pub async fn build_planner_heuristics(ctx: &Ctx, agent: &Agent, payload: &Value) -> Value {
    let goal = payload.get("goal").and_then(Value::as_str).unwrap_or("");
    let allowlist = agent.allowlist();
    let domain = classify_goal_domain::<&str>(goal, &[]);
    let signature = build_goal_signature(goal);

    let hints: Vec<Value> = match pattern_hints(ctx, &signature, domain).await {
        Ok(patterns) => patterns
            .into_iter()
            .map(|pattern| {
                json!({
                    "goal_signature": pattern.goal_signature,
                    "tool_sequence": pattern.tool_sequence,
                    "success_rate": num(pattern.success_rate),
                    "sample_size": pattern.sample_size,
                    "recommended_strategy": pattern.recommended_strategy,
                })
            })
            .collect(),
        Err(err) => {
            tracing::debug!("episode patterns not available: {err}");
            Vec::new()
        }
    };

    json!({
        "goal_signature": signature,
        "domain": domain,
        "initial_tools": select_initial_tools(goal, &allowlist),
        "fallback_tools": select_fallback_tools(goal, None, &allowlist),
        "pattern_hints": hints,
    })
}
