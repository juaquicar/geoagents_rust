//! Persistence of the steps of a run.

use std::time::Instant;

use serde_json::{json, Value};
use sqlx::PgPool;

use crate::models::RunStep;

/// Records a step of the run with an atomic incremental idx.
///
/// `UPDATE ... RETURNING` is atomic: two steps of a parallel wave never get
/// the same idx.
pub async fn log_step(
    pool: &PgPool,
    run_id: i64,
    kind: &str,
    name: &str,
    input_json: Value,
    output_json: Value,
    latency_ms: i64,
    error: &str,
) -> sqlx::Result<RunStep> {
    let idx: i32 =
        sqlx::query_scalar("UPDATE runs SET step_seq = step_seq + 1 WHERE id = $1 RETURNING step_seq")
            .bind(run_id)
            .fetch_one(pool)
            .await?;
    let input_json = if input_json.is_null() { json!({}) } else { input_json };
    let output_json = if output_json.is_null() { json!({}) } else { output_json };
    sqlx::query_as(
        "INSERT INTO run_steps (run_id, idx, kind, name, input_json, output_json, latency_ms, error) \
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8) RETURNING *",
    )
    .bind(run_id)
    .bind(idx)
    .bind(kind)
    .bind(crate::util::truncate_chars(name, 120))
    .bind(input_json)
    .bind(output_json)
    .bind(latency_ms.clamp(0, i32::MAX as i64) as i32)
    .bind(error)
    .fetch_one(pool)
    .await
}

/// Milliseconds since `started`.
pub fn latency_ms(started: Instant) -> i64 {
    crate::util::elapsed_ms(started)
}
