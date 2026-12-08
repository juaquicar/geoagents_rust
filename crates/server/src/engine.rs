//! The slow, external parts of a request: executing a run and inspecting a
//! GIS database. They sit behind a trait so that the HTTP layer can be tested
//! without an LLM or a remote database (the Python tests patch the same
//! functions).

use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;
use geoagents_common::models::{Agent, Run};
use geoagents_common::{App, Ctx, Settings};
use geoagents_core::background::Launch;
use serde_json::Value;

#[async_trait]
pub trait Engine: Send + Sync + 'static {
    /// Marks the run as `running`. False if it is already executing.
    async fn claim_run(&self, app: &Arc<App>, run_id: i64) -> Result<bool> {
        geoagents_core::background::claim_run(app, run_id).await
    }

    /// Executes a claimed run to the end and returns its row.
    async fn execute_run(&self, ctx: &Ctx, run_id: i64) -> Result<Run> {
        geoagents_core::runner::execute_run(ctx, run_id).await
    }

    async fn start_background_run(&self, app: &Arc<App>, run_id: i64) -> Result<Launch> {
        geoagents_core::background::start_background_run(app, run_id).await
    }

    /// Layer catalog of the agent, read from its GIS connections.
    async fn inspect_agent_gis(&self, settings: &Settings, agent: &Agent) -> Result<Vec<Value>> {
        geoagents_gis::inspect::inspect_agent_gis(settings, agent).await
    }
}

/// The real thing.
pub struct DefaultEngine;

impl Engine for DefaultEngine {}
