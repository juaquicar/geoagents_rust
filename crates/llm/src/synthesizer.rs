//! (stub — contract) Synthesizer. Port of agents_llm/synthesizer.py.

use anyhow::Result;
use geoagents_common::Ctx;
use serde_json::Value;

pub struct SynthesisInput<'a> {
    pub goal: &'a str,
    pub agent_name: &'a str,
    pub agent_profile: &'a str,
    pub plan: &'a Value,
    pub step_outputs: &'a [Value],
    pub session_context: Option<&'a [Value]>,
    pub language: &'a str,
}

pub fn extract_structured_facts(_step_outputs: &[Value]) -> Vec<Value> {
    todo!()
}

pub fn build_tool_facts(_step_outputs: &[Value]) -> Vec<Value> {
    todo!()
}

pub fn build_verification_summary(_step_outputs: &[Value]) -> Value {
    todo!()
}

/// Returns `{"final_text": "..."}`.
pub async fn synthesize_run(_ctx: &Ctx, _input: SynthesisInput<'_>) -> Result<Value> {
    todo!()
}
