//! (stub — contract) What a run highlights on the map. Port of agents_core/map_selection.py.

use anyhow::Result;
use geoagents_common::models::{Agent, Run};
use geoagents_common::Ctx;
use serde_json::Value;

/// Selection stored in the run output (or rebuilt from its executed outputs).
pub fn selection_for_run(_run: &Run, _agent: &Agent) -> Value {
    todo!()
}

/// GeoJSON features of a selection. `ctx.agent` must be the agent of the run.
/// Returns `(features, truncated)`.
pub async fn selection_to_features(
    _ctx: &Ctx,
    _selection: &Value,
    _catalog: &[Value],
    _limit: i64,
) -> Result<(Vec<Value>, bool)> {
    todo!()
}
