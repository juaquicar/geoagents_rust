//! Integration tests of the background execution of runs: exclusive claims,
//! the limit of concurrent runs, the worker queue and the safety net for
//! unexpected errors.

mod support;

use std::sync::Arc;
use std::time::Duration;

use geoagents_common::models::Run;
use geoagents_common::ToolResult;
use geoagents_core::background::{
    active_background_runs, claim_next_queued_run, claim_run, enqueue_run, run_claimed_with,
    start_background_run_with, wait_for_background_run, Launch,
};
use serde_json::json;
use support::*;

const QUERY: &str = "spatial.query_layer";

/// The registry of background tasks is one per process: the tests that look
/// at it run one at a time.
static REGISTRY_TESTS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn one_step_plan() -> serde_json::Value {
    plan(vec![tool_step("s1", "portales", json!({}))])
}

async fn make_stale(env: &Env, run: &Run, seconds: i64) {
    sqlx::query("UPDATE runs SET started_at = now() - make_interval(secs => $2) WHERE id = $1")
        .bind(run.id)
        .bind(seconds as f64)
        .execute(env.db())
        .await
        .unwrap();
}

// ── Claims ─────────────────────────────────────────────────────────────────

#[tokio::test]
async fn claim_is_exclusive_until_the_run_goes_stale() {
    with_env(|_| {}, vec![], |env| async move {
        let run = env.goal_run(&[], "portales").await;
        assert!(claim_run(&env.app, run.id).await.unwrap());
        let claimed = env.reload(&run).await;
        assert_eq!(claimed.status, "running");
        assert!(claimed.started_at.is_some());
        assert!(!claim_run(&env.app, run.id).await.unwrap());

        // A run that has been "running" for too long (restarted process) can be launched again.
        make_stale(&env, &run, 3600).await;
        assert!(claim_run(&env.app, run.id).await.unwrap());
    })
    .await;
}

#[tokio::test]
async fn finished_run_can_be_executed_again() {
    with_env(|_| {}, vec![], |env| async move {
        let run = env.goal_run(&[], "portales").await;
        sqlx::query("UPDATE runs SET status = 'failed', error = 'antes falló', ended_at = now(), enqueued_at = now() WHERE id = $1")
            .bind(run.id)
            .execute(env.db())
            .await
            .unwrap();
        assert!(claim_run(&env.app, run.id).await.unwrap());
        let run = env.reload(&run).await;
        assert_eq!((run.status.as_str(), run.error.as_str()), ("running", ""));
        assert!(run.ended_at.is_none() && run.enqueued_at.is_none());
    })
    .await;
}

// ── Tasks of the process ───────────────────────────────────────────────────

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn background_run_finishes_and_cannot_be_launched_twice() {
    let _serial = REGISTRY_TESTS.lock().await;
    let release = Arc::new(tokio::sync::Semaphore::new(0));
    let gate = release.clone();
    let tools = vec![tool(QUERY, move |_| {
        let gate = gate.clone();
        async move {
            let _ = tokio::time::timeout(Duration::from_secs(10), gate.acquire()).await;
            ToolResult::ok(json!({"layer": "portales", "items": []}))
        }
    })];
    with_env(|_| {}, tools, |env| async move {
        let run = env.goal_run(&[QUERY], "portales").await;
        let llm = Arc::new(FakeLlm::new(vec![one_step_plan()], "hecho"));

        assert_eq!(start_background_run_with(&env.app, run.id, llm.clone()).await.unwrap(), Launch::Started);
        // While it runs: it cannot be launched again and it is not finished.
        assert_eq!(
            start_background_run_with(&env.app, run.id, llm.clone()).await.unwrap(),
            Launch::AlreadyRunning
        );
        assert!(!claim_run(&env.app, run.id).await.unwrap());
        assert_eq!(active_background_runs(), 1);
        assert!(!wait_for_background_run(run.id, Some(Duration::from_millis(100))).await);
        let running = env.reload(&run).await;
        assert_eq!((running.status.as_str(), running.final_text.as_str()), ("running", ""));

        release.add_permits(1);
        assert!(wait_for_background_run(run.id, Some(Duration::from_secs(20))).await);

        let finished = env.reload(&run).await;
        assert_eq!(finished.status, "succeeded", "{}", finished.error);
        assert_eq!(finished.final_text, "hecho");
        let names = env.step_names(&run).await;
        assert_eq!(names.first().unwrap(), "system:run.start");
        assert!(names.contains(&"llm:llm.plan".to_string()));
        assert!(names.contains(&"tool:spatial.query_layer".to_string()));
        assert_eq!(names.last().unwrap(), "system:run.end");
        assert_eq!(active_background_runs(), 0);
        assert_eq!(llm.plan_count(), 1);
        // A run nobody launched is "no longer running".
        assert!(wait_for_background_run(run.id, None).await);
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn background_runs_are_limited() {
    let _serial = REGISTRY_TESTS.lock().await;
    with_env(|settings| settings.async_max_runs = 1, vec![], |env| async move {
        let release = Arc::new(tokio::sync::Semaphore::new(0));
        let llm = Arc::new(FakeLlm { gate: Some(release.clone()), ..FakeLlm::new(vec![plan(vec![])], "hecho") });
        let agent = env.agent(&[], json!({})).await;
        let first = env.run(&agent, json!({"goal": "portales"})).await;
        let second = env.run(&agent, json!({"goal": "portales"})).await;

        assert_eq!(start_background_run_with(&env.app, first.id, llm.clone()).await.unwrap(), Launch::Started);
        assert_eq!(start_background_run_with(&env.app, second.id, llm.clone()).await.unwrap(), Launch::Busy);
        // The run that did not fit is left untouched.
        assert_eq!(env.reload(&second).await.status, "queued");

        release.add_permits(1);
        assert!(wait_for_background_run(first.id, Some(Duration::from_secs(20))).await);
        assert_eq!(env.reload(&first).await.status, "succeeded");

        // With the slot free again, the second one starts.
        release.add_permits(1);
        assert_eq!(start_background_run_with(&env.app, second.id, llm.clone()).await.unwrap(), Launch::Started);
        assert!(wait_for_background_run(second.id, Some(Duration::from_secs(20))).await);
        assert_eq!(env.reload(&second).await.status, "succeeded");
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unexpected_error_marks_run_failed() {
    let _serial = REGISTRY_TESTS.lock().await;
    with_env(|_| {}, vec![], |env| async move {
        // The model of the agent cannot be applied: the run never gets to start.
        let agent = env.agent(&[], json!({"llm_model": "gpt-agent"})).await;
        let run = env.run(&agent, json!({"goal": "portales"})).await;
        let llm = Arc::new(FakeLlm { with_model_error: Some("explota".into()), ..FakeLlm::default() });

        assert_eq!(start_background_run_with(&env.app, run.id, llm).await.unwrap(), Launch::Started);
        assert!(wait_for_background_run(run.id, Some(Duration::from_secs(20))).await);

        let run = env.reload(&run).await;
        assert_eq!(run.status, "failed");
        assert!(run.error.contains("explota"), "{}", run.error);
        assert!(run.ended_at.is_some());
        assert_eq!(active_background_runs(), 0);
    })
    .await;
}

#[tokio::test]
async fn panic_in_a_run_marks_it_failed() {
    let tools = vec![tool(QUERY, |_| async { panic!("tool gone wrong") })];
    with_env(|_| {}, tools, |env| async move {
        let run = env.goal_run(&[QUERY], "portales").await;
        assert!(claim_run(&env.app, run.id).await.unwrap());
        run_claimed_with(&env.app, run.id, &FakeLlm::new(vec![one_step_plan()], "hecho")).await;
        let run = env.reload(&run).await;
        assert_eq!(run.status, "failed");
        assert_eq!(run.error, "panic: tool gone wrong");
        assert!(run.ended_at.is_some());
    })
    .await;
}

// ── Worker queue ───────────────────────────────────────────────────────────

#[tokio::test]
async fn worker_mode_enqueues_instead_of_starting_a_task() {
    with_env(|settings| settings.run_executor = " Worker ".into(), vec![], |env| async move {
        let run = env.goal_run(&[], "portales").await;
        let llm = Arc::new(FakeLlm::default());
        assert_eq!(start_background_run_with(&env.app, run.id, llm.clone()).await.unwrap(), Launch::Queued);
        let queued = env.reload(&run).await;
        assert_eq!(queued.status, "queued");
        assert!(queued.enqueued_at.is_some());
        assert!(wait_for_background_run(run.id, Some(Duration::from_millis(10))).await);
        assert_eq!(llm.plan_count(), 0);
    })
    .await;
}

#[tokio::test]
async fn queue_is_fifo_and_each_run_is_claimed_once() {
    with_env(|_| {}, vec![], |env| async move {
        let agent = env.agent(&[], json!({})).await;
        let first = env.run(&agent, json!({"goal": "portales"})).await;
        let second = env.run(&agent, json!({"goal": "portales"})).await;
        let not_enqueued = env.run(&agent, json!({"goal": "portales"})).await;
        // Enqueued in the opposite order of their ids: the queue goes by time.
        assert_eq!(enqueue_run(&env.app, second.id).await.unwrap(), Launch::Queued);
        assert_eq!(enqueue_run(&env.app, first.id).await.unwrap(), Launch::Queued);

        let claimed = claim_next_queued_run(&env.app).await.unwrap().expect("first of the queue");
        assert_eq!(claimed.id, second.id);
        assert_eq!(claimed.status, "running");
        assert!(claimed.started_at.is_some());
        assert_eq!(enqueue_run(&env.app, second.id).await.unwrap(), Launch::AlreadyRunning);
        assert_eq!(claim_next_queued_run(&env.app).await.unwrap().unwrap().id, first.id);
        assert!(claim_next_queued_run(&env.app).await.unwrap().is_none());
        assert_eq!(env.reload(&not_enqueued).await.status, "queued");
    })
    .await;
}

#[tokio::test]
async fn stale_running_run_is_picked_up_again() {
    with_env(|settings| settings.run_stale_after_s = 60, vec![], |env| async move {
        let run = env.goal_run(&[], "portales").await;
        enqueue_run(&env.app, run.id).await.unwrap();
        assert!(claim_next_queued_run(&env.app).await.unwrap().is_some());
        assert!(claim_next_queued_run(&env.app).await.unwrap().is_none());
        make_stale(&env, &run, 120).await;
        assert_eq!(claim_next_queued_run(&env.app).await.unwrap().unwrap().id, run.id);

        // A run claimed directly (not from the queue) is never picked up by a worker.
        let direct = env.goal_run(&[], "portales").await;
        assert!(claim_run(&env.app, direct.id).await.unwrap());
        make_stale(&env, &direct, 120).await;
        make_stale(&env, &run, 0).await;
        assert!(claim_next_queued_run(&env.app).await.unwrap().is_none());
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn workers_drain_the_queue_without_overlapping() {
    let tools = vec![fixed_tool(QUERY, json!({"items": []}))];
    with_env(|_| {}, tools, |env| async move {
        let agent = env.agent(&[QUERY], json!({})).await;
        let mut runs = Vec::new();
        for _ in 0..3 {
            let run = env.run(&agent, json!({"goal": "portales"})).await;
            enqueue_run(&env.app, run.id).await.unwrap();
            runs.push(run);
        }
        let llm = Arc::new(FakeLlm::new(vec![one_step_plan()], "hecho"));

        // Two workers, as `run_worker --once --concurrency 2`.
        let mut workers = Vec::new();
        for _ in 0..2 {
            let (app, llm) = (env.app.clone(), llm.clone());
            workers.push(tokio::spawn(async move {
                let mut done = Vec::new();
                while let Some(run) = claim_next_queued_run(&app).await.unwrap() {
                    run_claimed_with(&app, run.id, llm.as_ref()).await;
                    done.push(run.id);
                }
                done
            }));
        }
        let mut executed = Vec::new();
        for worker in workers {
            executed.extend(worker.await.unwrap());
        }
        executed.sort();
        assert_eq!(executed, runs.iter().map(|run| run.id).collect::<Vec<_>>());

        for run in &runs {
            let run = env.reload(run).await;
            assert_eq!(run.status, "succeeded", "{}", run.error);
            assert_eq!(run.final_text, "hecho");
        }
        assert_eq!(llm.plan_count(), 3);
    })
    .await;
}
