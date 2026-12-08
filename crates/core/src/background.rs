//! Background execution of runs. Port of agents_core/background.py.
//!
//! `POST /api/runs/{id}/execute/?async=true` answers at once and the client
//! follows the progress with `GET /api/runs/{id}/progress/`. Who executes the
//! run is decided by `AGENTS_RUN_EXECUTOR`:
//!
//! - `thread` (default): a task of the web process itself. Nothing else is
//!   needed, but the tasks die with the process.
//! - `worker`: the run is queued in the database and picked up by the
//!   `run_worker` command, in one or several separate processes. The queue
//!   survives restarts of the web server and needs no broker.
//!
//! In both modes, a run that stays in `running` longer than
//! `AGENTS_RUN_STALE_AFTER_S` is considered hung: the worker picks it up
//! again and in `thread` mode it can be launched again.

use std::collections::HashMap;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Result;
use chrono::{DateTime, Utc};
use futures::FutureExt;
use geoagents_common::models::Run;
use geoagents_common::util::truncate_chars;
use geoagents_common::{App, Ctx};
use once_cell::sync::Lazy;
use tokio::sync::watch;

use crate::runner::{execute_run_with, DefaultLlm, RunLlm};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Launch {
    Started,
    AlreadyRunning,
    Busy,
    Queued,
}

impl Launch {
    /// The name of the outcome in the Python version (`started`, `busy`...).
    pub fn as_str(&self) -> &'static str {
        match self {
            Launch::Started => "started",
            Launch::AlreadyRunning => "already_running",
            Launch::Busy => "busy",
            Launch::Queued => "queued",
        }
    }
}

/// A background task: `done` turns true when it ends.
struct Task {
    token: u64,
    done: watch::Receiver<bool>,
}

/// Running background tasks of this process, by run id.
static TASKS: Lazy<Mutex<HashMap<i64, Task>>> = Lazy::new(Default::default);
/// Serializes the launches: counting the running tasks and claiming the run
/// must not interleave with another launch.
static LAUNCH_LOCK: Lazy<tokio::sync::Mutex<()>> = Lazy::new(Default::default);
static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn tasks() -> std::sync::MutexGuard<'static, HashMap<i64, Task>> {
    TASKS.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Before this moment a run in `running` is considered hung.
fn stale_before(app: &App, now: DateTime<Utc>) -> DateTime<Utc> {
    now - chrono::Duration::seconds(app.settings.run_stale_after_s)
}

/// A run that is not being executed: any status but `running`, or `running`
/// for too long.
const NOT_RUNNING: &str = "(status <> 'running' OR started_at < $3 OR started_at IS NULL)";

/// Marks the run as `running` atomically. False if another request is
/// already executing it: a double click does not launch the run twice.
pub async fn claim_run(app: &Arc<App>, run_id: i64) -> Result<bool> {
    let now = Utc::now();
    let claimed = sqlx::query(&format!(
        "UPDATE runs SET status = 'running', started_at = $2, ended_at = NULL, error = '', \
         enqueued_at = NULL WHERE id = $1 AND {NOT_RUNNING}"
    ))
    .bind(run_id)
    .bind(now)
    .bind(stale_before(app, now))
    .execute(&app.db)
    .await?;
    Ok(claimed.rows_affected() > 0)
}

/// Leaves the run in the worker queue. Queued or AlreadyRunning.
pub async fn enqueue_run(app: &Arc<App>, run_id: i64) -> Result<Launch> {
    let now = Utc::now();
    let queued = sqlx::query(&format!(
        "UPDATE runs SET status = 'queued', enqueued_at = $2, started_at = NULL, ended_at = NULL, \
         error = '' WHERE id = $1 AND {NOT_RUNNING}"
    ))
    .bind(run_id)
    .bind(now)
    .bind(stale_before(app, now))
    .execute(&app.db)
    .await?;
    Ok(if queued.rows_affected() > 0 { Launch::Queued } else { Launch::AlreadyRunning })
}

/// Reserves the oldest run of the queue (or a queued one that got stuck in
/// `running`). `SKIP LOCKED` lets several workers run without stepping on
/// each other.
pub async fn claim_next_queued_run(app: &Arc<App>) -> Result<Option<Run>> {
    let now = Utc::now();
    let run = sqlx::query_as(
        "UPDATE runs SET status = 'running', started_at = $1, ended_at = NULL, error = '' \
         WHERE id = ( \
             SELECT id FROM runs \
             WHERE enqueued_at IS NOT NULL \
               AND (status = 'queued' OR (status = 'running' AND started_at < $2)) \
             ORDER BY enqueued_at, id \
             LIMIT 1 \
             FOR UPDATE SKIP LOCKED \
         ) RETURNING *",
    )
    .bind(now)
    .bind(stale_before(app, now))
    .fetch_optional(&app.db)
    .await?;
    Ok(run)
}

/// Executes an already claimed run; any unexpected error leaves it `failed`.
pub async fn run_claimed(app: &Arc<App>, run_id: i64) {
    run_claimed_with(app, run_id, &DefaultLlm).await
}

/// [`run_claimed`] with the given planner and synthesizer.
pub async fn run_claimed_with(app: &Arc<App>, run_id: i64, llm: &dyn RunLlm) {
    let ctx = Ctx::new(app.clone());
    // execute_run already records its own failures; this is the safety net,
    // also for a panic in the middle of the run.
    let outcome = AssertUnwindSafe(execute_run_with(&ctx, run_id, llm)).catch_unwind().await;
    let error = match outcome {
        Ok(Ok(_)) => return,
        Ok(Err(err)) => format!("{err:#}"),
        Err(panic) => match panic.downcast_ref::<&str>() {
            Some(message) => format!("panic: {message}"),
            None => match panic.downcast_ref::<String>() {
                Some(message) => format!("panic: {message}"),
                None => "panic".to_string(),
            },
        },
    };
    tracing::error!("Run {run_id} failed in the background: {error}");
    let marked = sqlx::query(
        "UPDATE runs SET status = 'failed', error = $2, ended_at = now() WHERE id = $1 AND status = 'running'",
    )
    .bind(run_id)
    .bind(truncate_chars(&error, 2000))
    .execute(&app.db)
    .await;
    if let Err(err) = marked {
        tracing::error!("Run {run_id} could not be marked as failed: {err}");
    }
}

pub fn active_background_runs() -> usize {
    tasks().values().filter(|task| !*task.done.borrow()).count()
}

/// Takes the task out of the registry when it ends, however it ends.
struct TaskGuard {
    run_id: i64,
    token: u64,
    done: watch::Sender<bool>,
}

impl Drop for TaskGuard {
    fn drop(&mut self) {
        let mut tasks = tasks();
        // A stale run launched again has replaced the entry: it is not ours.
        if tasks.get(&self.run_id).is_some_and(|task| task.token == self.token) {
            tasks.remove(&self.run_id);
        }
        drop(tasks);
        let _ = self.done.send(true);
    }
}

/// Launches the run in the background: a tokio task (Started, or Busy if
/// AGENTS_ASYNC_MAX_RUNS are running) or the worker queue (Queued).
/// AlreadyRunning if it is already under way.
pub async fn start_background_run(app: &Arc<App>, run_id: i64) -> Result<Launch> {
    start_background_run_with(app, run_id, Arc::new(DefaultLlm)).await
}

/// [`start_background_run`] with the given planner and synthesizer.
pub async fn start_background_run_with(app: &Arc<App>, run_id: i64, llm: Arc<dyn RunLlm>) -> Result<Launch> {
    if app.settings.uses_worker() {
        return enqueue_run(app, run_id).await;
    }
    let _launching = LAUNCH_LOCK.lock().await;
    if active_background_runs() >= app.settings.async_max_runs {
        return Ok(Launch::Busy);
    }
    if !claim_run(app, run_id).await? {
        return Ok(Launch::AlreadyRunning);
    }

    let token = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    let (done_tx, done_rx) = watch::channel(false);
    tasks().insert(run_id, Task { token, done: done_rx });
    let guard = TaskGuard { run_id, token, done: done_tx };
    let app = app.clone();
    tokio::spawn(async move {
        let _guard = guard;
        run_claimed_with(&app, run_id, llm.as_ref()).await;
    });
    Ok(Launch::Started)
}

/// Waits for the background task of the run. True if it is no longer running.
pub async fn wait_for_background_run(run_id: i64, timeout: Option<Duration>) -> bool {
    let Some(mut done) = tasks().get(&run_id).map(|task| task.done.clone()) else {
        return true;
    };
    let finished = async {
        // An error means the task is gone, which also is "no longer running".
        let _ = done.wait_for(|done| *done).await;
    };
    match timeout {
        Some(timeout) => tokio::time::timeout(timeout, finished).await.is_ok(),
        None => {
            finished.await;
            true
        }
    }
}
