//! (stub — contract) Runner. Port of agents_core/runner.py.

use anyhow::Result;
use geoagents_common::models::Run;
use geoagents_common::Ctx;

/// Executes a run to the end (plan → execute → verify → replan → synthesize →
/// persist memory) and returns the updated row. Failures of the run itself
/// are recorded in the run (status `failed`), not returned as `Err`; `Err` is
/// only for infrastructure errors (the run does not exist, the database is down).
///
/// `ctx` is the base context (no agent needed): the runner loads the agent of
/// the run and applies its `llm_model`.
pub async fn execute_run(_ctx: &Ctx, _run_id: i64) -> Result<Run> {
    todo!()
}
