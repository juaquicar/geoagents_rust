//! (stub — contract) Planner. Port of agents_llm/planner.py.

use anyhow::Result;
use geoagents_common::models::{Agent, Run};
use geoagents_common::Ctx;
use serde_json::Value;

/// Condensed history of the previous runs of the same session (None if there is none).
pub async fn build_session_context(_ctx: &Ctx, _run: &Run) -> Option<Vec<Value>> {
    todo!()
}

/// Asks the LLM for a plan and validates / normalizes it.
/// `ctx.agent` must be the agent of the run. Returns `{"steps": [...], "_meta": {...}}`.
pub async fn plan_run(
    _ctx: &Ctx,
    _run: &Run,
    _agent: &Agent,
    _payload: &Value,
    _execution_context: Option<&Value>,
) -> Result<Value> {
    todo!()
}
