//! (stub — contract) Planner evals. Port of agents_llm/evals.py.

use anyhow::Result;
use geoagents_common::Ctx;
use serde_json::Value;

/// Loads and checks a suite file (`evals/planner_cases.json`).
pub fn load_suite(_path: &str) -> Result<Value> {
    todo!()
}

pub struct SuiteOptions<'a> {
    /// Case ids to run (None = all).
    pub only: Option<&'a [String]>,
    pub repeat: usize,
    pub workers: usize,
    /// Called with each case result as it finishes.
    pub on_result: Option<&'a (dyn Fn(&Value) + Send + Sync)>,
}

/// Runs the suite against the LLM in force in `ctx` and returns the report
/// (same JSON shape as the Python run_suite).
pub async fn run_suite(_ctx: &Ctx, _suite: &Value, _options: SuiteOptions<'_>) -> Result<Value> {
    todo!()
}
