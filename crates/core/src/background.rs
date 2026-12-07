//! (stub — contract) Background execution of runs. Port of agents_core/background.py.

use std::sync::Arc;

use anyhow::Result;
use geoagents_common::models::Run;
use geoagents_common::App;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Launch {
    Started,
    AlreadyRunning,
    Busy,
    Queued,
}

/// Marks the run as `running` atomically. False if another request is already executing it.
pub async fn claim_run(_app: &Arc<App>, _run_id: i64) -> Result<bool> {
    todo!()
}

/// Leaves the run in the worker queue. Queued or AlreadyRunning.
pub async fn enqueue_run(_app: &Arc<App>, _run_id: i64) -> Result<Launch> {
    todo!()
}

/// Reserves the oldest queued run (or a queued one stuck in `running`). SKIP LOCKED.
pub async fn claim_next_queued_run(_app: &Arc<App>) -> Result<Option<Run>> {
    todo!()
}

/// Executes an already claimed run; any unexpected error leaves it `failed`.
pub async fn run_claimed(_app: &Arc<App>, _run_id: i64) {
    todo!()
}

/// Launches the run in the background: a tokio task (Started, or Busy if
/// AGENTS_ASYNC_MAX_RUNS are running) or the worker queue (Queued).
pub async fn start_background_run(_app: &Arc<App>, _run_id: i64) -> Result<Launch> {
    todo!()
}

pub fn active_background_runs() -> usize {
    todo!()
}

/// Waits for the background task of the run. True if it is no longer running.
pub async fn wait_for_background_run(_run_id: i64, _timeout: Option<std::time::Duration>) -> bool {
    todo!()
}
