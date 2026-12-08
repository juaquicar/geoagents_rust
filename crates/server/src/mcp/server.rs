//! MCP server of GeoAgents: `POST /mcp`. Port of agents_mcp/server.py.
//!
//! Gives an assistant (Claude, ChatGPT, Claude Code...) the GIS agents of the
//! user: ask them in natural language or call their spatial tools directly,
//! always with the permissions of that user.
//!
//! Streamable HTTP transport in its minimal form: each JSON-RPC request gets
//! an `application/json` answer; there is no session and no SSE stream.
//!
//! Authentication by `Authorization: Bearer`:
//! - an OAuth 2.1 access token issued by [`super::oauth`] (web connectors,
//!   Claude Code, MCP Inspector), bound to this resource;
//! - or the API token of the user (the one of `POST /api/token/`), for
//!   scripts and clients that can be given a header.

use std::sync::Arc;

use axum::extract::State;
use axum::http::header::HeaderValue;
use axum::http::{Method, StatusCode};
use axum::response::Response;
use chrono::{DateTime, Duration, Utc};
use geoagents_common::models::{Agent, Run, User};
use geoagents_common::util::{as_f64, as_i64, num, truncate_chars, truthy};
use geoagents_core::map_selection::{selection_for_run, selection_to_features};
use once_cell::sync::Lazy;
use serde_json::{json, Map, Value};

use super::oauth::{self, ACCESS_TOKEN_PREFIX, MCP_PATH, OAUTH_SCOPE};
use crate::api::{fetch_visible_agent, fetch_visible_agents};
use crate::auth::user_for_token;
use crate::http::public_origin;
use crate::resp::{self, py_str, with_header, Req};
use crate::AppState;

pub const SERVER_NAME: &str = "geoagents";
pub const SERVER_VERSION: &str = "1.0.0";
pub const SUPPORTED_PROTOCOL_VERSIONS: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
pub const DEFAULT_PROTOCOL_VERSION: &str = "2025-06-18";

pub const INSTRUCTIONS: &str = "\
GeoAgents: GIS agents that answer questions about spatial data in PostGIS.

Each agent has its own layers (tables with geometry) and a set of read-only
spatial tools. Start with `list_agents`, then `describe_agent` to see the
layers, their fields and the values of their category fields.

Two ways to get an answer:
- `ask_agent`: ask in natural language. The agent plans, runs its tools,
  checks the result and writes the answer. Best for a complete question.
  Pass `session_id` back to keep a conversation going.
- `run_gis_tool`: call one spatial tool yourself with exact arguments
  (`list_gis_tools` gives their schemas). Best when you want the raw data or
  to chain several steps your own way.

Coordinates are WGS84 lon/lat. A bbox is {west, south, east, north}. Layer
and field names must be the ones of the agent's catalog. `get_run_geojson`
returns the features an answer refers to.
";

/// Error returned to the client as the result of the tool (`isError`).
struct ToolError(String);

/// What stops a tool: a message for the client, or an internal failure.
enum Stop {
    Tool(ToolError),
    Internal(anyhow::Error),
}

impl From<ToolError> for Stop {
    fn from(err: ToolError) -> Self {
        Stop::Tool(err)
    }
}

impl From<sqlx::Error> for Stop {
    fn from(err: sqlx::Error) -> Self {
        Stop::Internal(err.into())
    }
}

impl From<anyhow::Error> for Stop {
    fn from(err: anyhow::Error) -> Self {
        Stop::Internal(err)
    }
}

fn tool_error<T>(message: impl Into<String>) -> Result<T, Stop> {
    Err(Stop::Tool(ToolError(message.into())))
}

// ── Tool definitions ───────────────────────────────────────────────────────

/// The tools as `tools/list` returns them.
pub static TOOLS: Lazy<Value> = Lazy::new(|| {
    let agent = json!({"type": ["string", "integer"], "description": "Agent id or name (see list_agents)."});
    let bbox = json!({
        "type": "object",
        "description": "Area of interest in WGS84 degrees.",
        "properties": {
            "west": {"type": "number"}, "south": {"type": "number"},
            "east": {"type": "number"}, "north": {"type": "number"},
        },
        "required": ["west", "south", "east", "north"],
    });
    json!([
        {
            "name": "list_agents",
            "description": "GIS agents you can use, with their layers.",
            "inputSchema": {"type": "object", "properties": {}},
            "annotations": {"readOnlyHint": true},
        },
        {
            "name": "describe_agent",
            "description": "Layers of an agent: geometry type, fields, which fields can be filtered and the values \
                            of the category fields. Read it before asking or calling a tool.",
            "inputSchema": {"type": "object", "properties": {"agent": agent}, "required": ["agent"]},
            "annotations": {"readOnlyHint": true},
        },
        {
            "name": "ask_agent",
            "description": "Ask an agent a question in natural language. It plans, runs its spatial tools and returns \
                            the written answer, what it verified and which features answer the question. \
                            Takes from a few seconds to a minute.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "agent": agent,
                    "question": {"type": "string", "description": "The question, in any language."},
                    "bbox": bbox,
                    "zoom": {"type": "number", "description": "Map zoom that goes with bbox (optional)."},
                    "session_id": {
                        "type": "string",
                        "description": "Returned by a previous ask_agent; pass it to continue that conversation.",
                    },
                },
                "required": ["agent", "question"],
            },
            "annotations": {"readOnlyHint": true},
        },
        {
            "name": "list_gis_tools",
            "description": "Spatial tools an agent may run, with the JSON schema of their arguments.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "agent": agent,
                    "tool": {"type": "string", "description": "Only this tool (full schema)."},
                },
                "required": ["agent"],
            },
            "annotations": {"readOnlyHint": true},
        },
        {
            "name": "run_gis_tool",
            "description": "Run one spatial tool of an agent with exact arguments and get its raw result. \
                            No language model is involved. All tools are read-only.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "agent": agent,
                    "tool": {"type": "string", "description": "Tool name, e.g. spatial.query_layer."},
                    "args": {"type": "object", "description": "Arguments, following the tool's schema."},
                },
                "required": ["agent", "tool"],
            },
            "annotations": {"readOnlyHint": true},
        },
        {
            "name": "get_run",
            "description": "A run launched before: status, answer, the steps it executed and their verification.",
            "inputSchema": {
                "type": "object",
                "properties": {"run_id": {"type": "integer"}},
                "required": ["run_id"],
            },
            "annotations": {"readOnlyHint": true},
        },
        {
            "name": "get_run_geojson",
            "description": "GeoJSON FeatureCollection with the features a run's answer refers to.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "integer"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 500, "description": "Default 100."},
                },
                "required": ["run_id"],
            },
            "annotations": {"readOnlyHint": true},
        },
    ])
});

const TOOL_NAMES: [&str; 7] = [
    "list_agents",
    "describe_agent",
    "ask_agent",
    "list_gis_tools",
    "run_gis_tool",
    "get_run",
    "get_run_geojson",
];

// ── Python-style texts ─────────────────────────────────────────────────────

/// `repr(value)` of a JSON value, for the messages that quote what was sent.
pub(crate) fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => {
            let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
            let mut out = String::from(quote);
            for ch in text.chars() {
                match ch {
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    ch if ch == quote => {
                        out.push('\\');
                        out.push(ch);
                    }
                    ch => out.push(ch),
                }
            }
            out.push(quote);
            out
        }
        Value::Array(items) => format!("[{}]", items.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(map) => {
            let items: Vec<String> =
                map.iter().map(|(key, value)| format!("{}: {}", py_repr(&json!(key)), py_repr(value))).collect();
            format!("{{{}}}", items.join(", "))
        }
    }
}

/// `json.dumps(value, ensure_ascii=False)`: Python's separators (`, ` and `: `).
pub(crate) fn py_json_dumps(value: &Value) -> String {
    fn write(value: &Value, out: &mut String) {
        match value {
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write(item, out);
                }
                out.push(']');
            }
            Value::Object(map) => {
                out.push('{');
                for (i, (key, item)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&Value::String(key.clone()).to_string());
                    out.push_str(": ");
                    write(item, out);
                }
                out.push('}');
            }
            scalar => out.push_str(&scalar.to_string()),
        }
    }
    let mut out = String::new();
    write(value, &mut out);
    out
}

/// `str(datetime)` of an aware UTC datetime.
fn py_datetime_str(value: &DateTime<Utc>) -> String {
    if value.timestamp_subsec_micros() == 0 {
        value.format("%Y-%m-%d %H:%M:%S+00:00").to_string()
    } else {
        value.format("%Y-%m-%d %H:%M:%S%.6f+00:00").to_string()
    }
}

// ── Helpers ────────────────────────────────────────────────────────────────

async fn resolve_agent(state: &AppState, user: &User, reference: Option<&Value>) -> Result<Agent, Stop> {
    let reference = reference.cloned().unwrap_or(Value::Null);
    let text = reference.as_str().map(str::trim).unwrap_or("");
    let id = match &reference {
        Value::Number(number) => number.as_i64(),
        Value::String(_) if !text.is_empty() && text.chars().all(|ch| ch.is_ascii_digit()) => text.parse().ok(),
        _ => None,
    };
    let mut agent = match id {
        Some(id) => fetch_visible_agent(state.db(), user, id).await?.filter(|agent| agent.is_active),
        None => None,
    };
    if agent.is_none() && !text.is_empty() {
        agent = fetch_visible_agents(state.db(), user, "AND a.is_active ORDER BY a.id")
            .await?
            .into_iter()
            .find(|agent| agent.name.to_lowercase() == text.to_lowercase());
    }
    match agent {
        Some(agent) => Ok(agent),
        None => tool_error(format!(
            "Agent not found or not available to you: {}. Use list_agents.",
            py_repr(&reference)
        )),
    }
}

async fn resolve_run(state: &AppState, user: &User, run_id: Option<&Value>) -> Result<Run, Stop> {
    let reference = run_id.cloned().unwrap_or(Value::Null);
    let run: Option<Run> = match as_i64(&reference) {
        Some(id) => {
            sqlx::query_as("SELECT * FROM runs WHERE id = $1 AND user_id = $2")
                .bind(id)
                .bind(user.id)
                .fetch_optional(state.db())
                .await?
        }
        None => None,
    };
    match run {
        Some(run) => Ok(run),
        None => tool_error(format!("Run not found: {}", py_repr(&reference))),
    }
}

/// True for the values `_layer_summary` leaves out: None, "", [] and {}.
fn is_blank(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::String(text) => text.is_empty(),
        Value::Array(items) => items.is_empty(),
        Value::Object(map) => map.is_empty(),
        _ => false,
    }
}

fn layer_summary(layer: &Value) -> Value {
    const KEYS: [&str; 10] = [
        "name", "geometry_kind", "schema", "table", "geom_type", "srid", "id_col", "fields", "filter_fields",
        "field_values",
    ];
    let mut summary = Map::new();
    for key in KEYS {
        if let Some(value) = layer.get(key).filter(|value| !is_blank(value)) {
            summary.insert(key.to_string(), value.clone());
        }
    }
    Value::Object(summary)
}

fn agent_summary(agent: &Agent) -> Value {
    json!({
        "id": agent.id,
        "name": agent.name,
        "profile": agent.profile,
        "about": truncate_chars(agent.system_prompt.trim(), 400),
        "layers": agent.layers().iter().map(|layer| layer.get("name").cloned().unwrap_or(Value::Null)).collect::<Vec<_>>(),
        "tool_count": agent.tool_allowlist.as_array().map(Vec::len).unwrap_or(0),
    })
}

/// Claims and executes a run to the end, as a synchronous `execute/`.
async fn execute(state: &AppState, run: Run) -> Result<Run, Stop> {
    if !state.engine.claim_run(&state.app, run.id).await? {
        return tool_error("The run is already executing.");
    }
    let engine = Arc::clone(&state.engine);
    let ctx = state.ctx();
    let run_id = run.id;
    // In its own task: the run ends even if the client goes away.
    let finished = tokio::spawn(async move { engine.execute_run(&ctx, run_id).await })
        .await
        .map_err(|err| anyhow::anyhow!("the run task failed: {err}"))??;
    Ok(finished)
}

fn steps_summary(output: &Value) -> Vec<Value> {
    let Some(steps) = output.get("executed_outputs").and_then(Value::as_array) else { return Vec::new() };
    steps
        .iter()
        .filter(|step| step.is_object())
        .map(|step| {
            let truthy_or = |key: &str| step.get(key).filter(|value| truthy(value)).cloned();
            let entries = [
                ("id", step.get("id").cloned()),
                ("tool", step.get("name").cloned()),
                ("args", truthy_or("resolved_args").or_else(|| step.get("args").cloned())),
                ("ok", step.get("ok").cloned()),
                ("latency_ms", step.get("latency_ms").cloned()),
                ("error", truthy_or("error")),
                ("verification", step.get("verification").and_then(|v| v.get("status")).cloned()),
            ];
            let summary: Map<String, Value> = entries
                .into_iter()
                .filter_map(|(key, value)| value.filter(|value| !value.is_null()).map(|value| (key.to_string(), value)))
                .collect();
            Value::Object(summary)
        })
        .collect()
}

fn run_summary(run: &Run, agent: &Agent, with_steps: bool) -> Value {
    let output = &run.output_json;
    let selection = if run.status == "succeeded" { selection_for_run(run, agent) } else { json!({}) };
    let counts: Map<String, Value> = output
        .get("verification_summary")
        .and_then(|summary| summary.get("counts"))
        .and_then(Value::as_object)
        .map(|counts| counts.iter().filter(|(_, v)| truthy(v)).map(|(k, v)| (k.clone(), v.clone())).collect())
        .unwrap_or_default();
    let map: Vec<Value> = selection
        .get("layers")
        .and_then(Value::as_array)
        .map(|layers| {
            layers
                .iter()
                .map(|item| {
                    json!({
                        "layer": item.get("layer"),
                        "role": item.get("role"),
                        "features": item.get("ids").and_then(Value::as_array).map(Vec::len).unwrap_or(0),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let mut data = json!({
        "run_id": run.id,
        "agent": agent.name,
        "status": run.status,
        "answer": run.final_text,
        "session_id": if run.session_id.is_empty() { Value::Null } else { json!(run.session_id) },
        "verification": counts,
        "map": map,
    });
    if !run.error.is_empty() {
        data["error"] = json!(run.error);
    }
    if with_steps {
        data["question"] = run.input_json.get("goal").cloned().unwrap_or(Value::Null);
        data["steps"] = Value::Array(steps_summary(output));
    }
    data
}

async fn create_run(state: &AppState, agent: &Agent, user: &User, input: Value, session_id: &str) -> sqlx::Result<Run> {
    sqlx::query_as("INSERT INTO runs (agent_id, user_id, input_json, session_id) VALUES ($1, $2, $3, $4) RETURNING *")
        .bind(agent.id)
        .bind(user.id)
        .bind(input)
        .bind(session_id)
        .fetch_one(state.db())
        .await
}

// ── Tools ──────────────────────────────────────────────────────────────────

async fn tool_list_agents(state: &AppState, user: &User) -> Result<Value, Stop> {
    let agents = fetch_visible_agents(state.db(), user, "AND a.is_active ORDER BY a.name").await?;
    Ok(json!({"agents": agents.iter().map(agent_summary).collect::<Vec<_>>()}))
}

async fn tool_describe_agent(state: &AppState, user: &User, args: &Value) -> Result<Value, Stop> {
    let agent = resolve_agent(state, user, args.get("agent")).await?;
    let mut tools = geoagents_common::util::str_list(Some(&agent.tool_allowlist));
    tools.sort();
    let mut data = agent_summary(&agent);
    data["layers"] = agent.layers().iter().map(layer_summary).collect();
    data["tools"] = json!(tools);
    data["catalog_updated_at"] =
        agent.gis_catalog_updated_at.as_ref().map(|at| json!(py_datetime_str(at))).unwrap_or(Value::Null);
    Ok(data)
}

async fn tool_ask_agent(state: &AppState, user: &User, args: &Value) -> Result<Value, Stop> {
    let agent = resolve_agent(state, user, args.get("agent")).await?;
    let question = args.get("question").filter(|value| truthy(value)).map(py_str).unwrap_or_default();
    let question = question.trim();
    if question.is_empty() {
        return tool_error("question is required");
    }

    let mut payload = json!({"goal": question});
    if let Some(bbox) = args.get("bbox").filter(|bbox| bbox.is_object()) {
        let mut bounds = Map::new();
        for key in ["west", "south", "east", "north"] {
            match bbox.get(key).and_then(as_f64) {
                Some(value) => bounds.insert(key.to_string(), num(value)),
                None => return tool_error("bbox needs numeric west, south, east and north"),
            };
        }
        payload["map_context"] = json!({"bbox": bounds});
        if let Some(zoom) = args.get("zoom").filter(|zoom| !zoom.is_null()) {
            payload["map_context"]["zoom"] = zoom.clone();
        }
    }

    let given = args.get("session_id").filter(|value| truthy(value)).map(py_str).unwrap_or_default();
    let mut session_id = truncate_chars(given.trim(), 64);
    if session_id.is_empty() {
        session_id = uuid::Uuid::new_v4().simple().to_string();
    }
    let run = create_run(state, &agent, user, payload, &session_id).await?;
    let run = execute(state, run).await?;
    Ok(run_summary(&run, &agent, false))
}

async fn tool_list_gis_tools(state: &AppState, user: &User, args: &Value) -> Result<Value, Stop> {
    let agent = resolve_agent(state, user, args.get("agent")).await?;
    let mut catalog = state.app.registry.export_catalog(&agent.allowlist());
    let only = args.get("tool").filter(|value| truthy(value)).map(py_str).unwrap_or_default();
    let only = only.trim();
    if !only.is_empty() {
        catalog.retain(|tool| tool["name"] == only);
        if catalog.is_empty() {
            return tool_error(format!("Tool not available for this agent: {only}"));
        }
    }
    Ok(json!({"agent": agent.name, "tools": catalog}))
}

async fn tool_run_gis_tool(state: &AppState, user: &User, args: &Value) -> Result<Value, Stop> {
    let agent = resolve_agent(state, user, args.get("agent")).await?;
    let tool = args.get("tool").filter(|value| truthy(value)).map(py_str).unwrap_or_default();
    let tool = tool.trim();
    let tool_args = args.get("args").filter(|value| truthy(value)).cloned().unwrap_or_else(|| json!({}));
    if tool.is_empty() {
        return tool_error("tool is required");
    }
    if !tool_args.is_object() {
        return tool_error("args must be an object");
    }
    let allowlist = agent.allowlist();
    if !allowlist.is_empty() && !allowlist.iter().any(|name| name == tool) {
        return tool_error(format!("Tool not available for this agent: {tool}. Use list_gis_tools."));
    }

    let input = json!({"tool_call": {"name": tool, "args": tool_args}});
    let run = create_run(state, &agent, user, input, "").await?;
    let run = execute(state, run).await?;
    let output = &run.output_json;
    if run.status != "succeeded" {
        let message = output
            .get("error")
            .filter(|value| truthy(value))
            .map(py_str)
            .or_else(|| (!run.error.is_empty()).then(|| run.error.clone()))
            .unwrap_or_else(|| "The tool failed".to_string());
        return tool_error(message);
    }
    Ok(json!({"run_id": run.id, "tool": tool, "data": output.get("data")}))
}

async fn run_agent(state: &AppState, run: &Run) -> Result<Agent, Stop> {
    match Agent::get(state.db(), run.agent_id).await? {
        Some(agent) => Ok(agent),
        None => Err(Stop::Internal(anyhow::anyhow!("run {} has no agent", run.id))),
    }
}

async fn tool_get_run(state: &AppState, user: &User, args: &Value) -> Result<Value, Stop> {
    let run = resolve_run(state, user, args.get("run_id")).await?;
    let agent = run_agent(state, &run).await?;
    Ok(run_summary(&run, &agent, true))
}

async fn tool_get_run_geojson(state: &AppState, user: &User, args: &Value) -> Result<Value, Stop> {
    let run = resolve_run(state, user, args.get("run_id")).await?;
    let agent = run_agent(state, &run).await?;
    let limit = match args.get("limit").filter(|value| truthy(value)) {
        Some(value) => as_i64(value).unwrap_or(100),
        None => 100,
    }
    .clamp(1, 500);
    let selection = selection_for_run(&run, &agent);
    let catalog = agent.layers().to_vec();
    let ctx = state.ctx().with_agent(Arc::new(agent));
    let (features, truncated) = selection_to_features(&ctx, &selection, &catalog, limit).await?;
    Ok(json!({"type": "FeatureCollection", "features": features, "run_id": run.id, "truncated": truncated}))
}

/// Runs a tool and wraps its result as MCP content. `Err` is an internal
/// failure (JSON-RPC error); a `ToolError` is a result with `isError`.
async fn call_tool(state: &AppState, user: &User, name: &str, arguments: &Value) -> anyhow::Result<Value> {
    let outcome = match name {
        "list_agents" => tool_list_agents(state, user).await,
        "describe_agent" => tool_describe_agent(state, user, arguments).await,
        "ask_agent" => tool_ask_agent(state, user, arguments).await,
        "list_gis_tools" => tool_list_gis_tools(state, user, arguments).await,
        "run_gis_tool" => tool_run_gis_tool(state, user, arguments).await,
        "get_run" => tool_get_run(state, user, arguments).await,
        "get_run_geojson" => tool_get_run_geojson(state, user, arguments).await,
        other => anyhow::bail!("unknown tool {other}"),
    };
    let payload = match outcome {
        Ok(payload) => payload,
        Err(Stop::Tool(ToolError(message))) => {
            return Ok(json!({"content": [{"type": "text", "text": format!("Error: {message}")}], "isError": true}));
        }
        Err(Stop::Internal(err)) => return Err(err),
    };

    let text = py_json_dumps(&payload);
    let limit = state.settings().mcp_max_result_chars;
    let length = text.chars().count();
    if length > limit {
        // A huge result does not fit in the context of the assistant: it is
        // cut and said so, so that it asks for less.
        let cut = format!(
            "{}\n\n[Result cut: {length} characters, only the first {limit} are shown. \
             Ask for less: a lower limit, filters or a smaller bbox.]",
            truncate_chars(&text, limit)
        );
        return Ok(json!({"content": [{"type": "text", "text": cut}], "isError": false}));
    }
    Ok(json!({"content": [{"type": "text", "text": text}], "structuredContent": payload, "isError": false}))
}

// ── JSON-RPC ───────────────────────────────────────────────────────────────

fn rpc_error(request_id: &Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}})
}

fn rpc_result(request_id: &Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": request_id, "result": result})
}

/// JSON-RPC answer, or None if the message was a notification.
pub async fn handle_message(state: &AppState, user: &User, message: &Value) -> Option<Value> {
    let Some(object) = message.as_object().filter(|object| object.get("jsonrpc") == Some(&json!("2.0"))) else {
        return Some(rpc_error(&Value::Null, -32600, "Invalid Request"));
    };
    let request_id = object.get("id").cloned().unwrap_or(Value::Null);
    let is_notification = !object.contains_key("id");
    let Some(method) = object.get("method").and_then(Value::as_str) else {
        return (!is_notification).then(|| rpc_error(&request_id, -32600, "Invalid Request"));
    };
    if is_notification {
        return None;
    }
    let empty = json!({});
    let params = object.get("params").filter(|params| params.is_object()).unwrap_or(&empty);

    Some(match method {
        "initialize" => {
            let requested = params.get("protocolVersion").and_then(Value::as_str);
            let version = requested
                .filter(|version| SUPPORTED_PROTOCOL_VERSIONS.contains(version))
                .unwrap_or(DEFAULT_PROTOCOL_VERSION);
            rpc_result(
                &request_id,
                json!({
                    "protocolVersion": version,
                    "capabilities": {"tools": {"listChanged": false}},
                    "serverInfo": {"name": SERVER_NAME, "title": "GeoAgents", "version": SERVER_VERSION},
                    "instructions": INSTRUCTIONS,
                }),
            )
        }
        "ping" => rpc_result(&request_id, json!({})),
        "tools/list" => rpc_result(&request_id, json!({"tools": *TOOLS})),
        "tools/call" => {
            let name = params.get("name").cloned().unwrap_or(Value::Null);
            let arguments = params.get("arguments").filter(|value| truthy(value)).cloned().unwrap_or_else(|| json!({}));
            if !arguments.is_object() {
                return Some(rpc_error(&request_id, -32602, "arguments must be an object"));
            }
            let Some(tool) = name.as_str().filter(|name| TOOL_NAMES.contains(name)) else {
                return Some(rpc_error(&request_id, -32602, &format!("Unknown tool: {}", py_str(&name))));
            };
            match call_tool(state, user, tool, &arguments).await {
                Ok(result) => rpc_result(&request_id, result),
                Err(err) => {
                    tracing::error!("MCP: tool {tool} failed: {err:#}");
                    rpc_error(&request_id, -32603, "Internal error running the tool")
                }
            }
        }
        "prompts/list" => rpc_result(&request_id, json!({"prompts": []})),
        "resources/list" => rpc_result(&request_id, json!({"resources": []})),
        "resources/templates/list" => rpc_result(&request_id, json!({"resourceTemplates": []})),
        other => rpc_error(&request_id, -32601, &format!("Method not supported: {other}")),
    })
}

// ── Authentication ─────────────────────────────────────────────────────────

/// User of the Bearer, or None. The reason of a rejection goes to the log,
/// never the token.
async fn authenticate(state: &AppState, req: &Req) -> sqlx::Result<Option<User>> {
    let header = req.header("authorization");
    if header.len() < 7 || !header[..7].eq_ignore_ascii_case("bearer ") {
        return Ok(None); // normal first step of a connector: it has no token yet
    }
    let raw = header[7..].trim();

    if raw.starts_with(ACCESS_TOKEN_PREFIX) {
        let Some((token, user)) = oauth::resolve_access_token(state, raw).await? else {
            tracing::warn!("MCP: 401, unknown, expired or revoked OAuth token");
            return Ok(None);
        };
        let expected = format!("{}{MCP_PATH}", public_origin(state.settings(), &req.headers));
        if !token.resource.is_empty() && !oauth::same_resource(&token.resource, &expected) {
            tracing::warn!(
                "MCP: 401, OAuth token of another resource (client={} user={} resource={:?})",
                token.client_id,
                token.user_id,
                token.resource
            );
            return Ok(None);
        }
        let now = Utc::now();
        if token.last_used_at.is_none_or(|at| at < now - Duration::minutes(1)) {
            sqlx::query("UPDATE oauth_tokens SET last_used_at = $1 WHERE id = $2")
                .bind(now)
                .bind(token.id)
                .execute(state.db())
                .await?;
        }
        return Ok(Some(user));
    }

    match user_for_token(state.db(), raw).await? {
        Some(user) if user.is_active => Ok(Some(user)),
        _ => {
            tracing::warn!("MCP: 401, unknown API token");
            Ok(None)
        }
    }
}

fn unauthorized(state: &AppState, req: &Req) -> Response {
    let body = rpc_error(&Value::Null, -32001, "Missing, expired or revoked access token");
    // RFC 9728: the pointer to the resource metadata is what makes the client
    // start the OAuth flow. The exact URL it used is announced.
    let origin = public_origin(state.settings(), &req.headers);
    let challenge = format!(
        "Bearer realm=\"geoagents\", resource_metadata=\"{origin}/.well-known/oauth-protected-resource{}\", \
         scope=\"{OAUTH_SCOPE}\"",
        req.path
    );
    with_header(resp::json(StatusCode::UNAUTHORIZED, &body), "www-authenticate", &challenge)
}

fn cors(mut response: Response) -> Response {
    let headers = response.headers_mut();
    headers.insert("access-control-allow-origin", HeaderValue::from_static("*"));
    headers.insert(
        "access-control-allow-headers",
        HeaderValue::from_static("Authorization, Content-Type, MCP-Protocol-Version, Mcp-Session-Id"),
    );
    headers.insert("access-control-allow-methods", HeaderValue::from_static("POST, OPTIONS"));
    headers.insert("access-control-expose-headers", HeaderValue::from_static("WWW-Authenticate"));
    response
}

/// `POST /mcp`
pub async fn mcp_endpoint(State(state): State<AppState>, req: Req) -> Response {
    if !state.settings().mcp_enabled {
        return resp::not_found_page();
    }
    match req.method {
        Method::POST => {}
        Method::OPTIONS => return cors(resp::empty(StatusCode::NO_CONTENT)),
        _ => return cors(with_header(resp::empty(StatusCode::METHOD_NOT_ALLOWED), "allow", "POST")),
    }
    let user = match authenticate(&state, &req).await {
        Ok(Some(user)) => user,
        Ok(None) => return cors(unauthorized(&state, &req)),
        Err(err) => {
            tracing::error!("MCP: authentication failed: {err}");
            return resp::server_error();
        }
    };
    let message: Value = match std::str::from_utf8(&req.body).map(|text| if text.is_empty() { "null" } else { text }) {
        Ok(text) => match serde_json::from_str(text) {
            Ok(message) => message,
            Err(_) => return cors(resp::json(StatusCode::BAD_REQUEST, &rpc_error(&Value::Null, -32700, "Parse error"))),
        },
        Err(_) => return cors(resp::json(StatusCode::BAD_REQUEST, &rpc_error(&Value::Null, -32700, "Parse error"))),
    };

    if let Some(batch) = message.as_array() {
        let mut responses = Vec::new();
        for item in batch {
            if let Some(response) = handle_message(&state, &user, item).await {
                responses.push(response);
            }
        }
        if responses.is_empty() {
            return cors(resp::empty(StatusCode::ACCEPTED));
        }
        return cors(resp::ok(&Value::Array(responses)));
    }
    match handle_message(&state, &user, &message).await {
        Some(response) => cors(resp::ok(&response)),
        None => cors(resp::empty(StatusCode::ACCEPTED)),
    }
}

/// `/mcp/health`
pub async fn health(State(state): State<AppState>) -> Response {
    if !state.settings().mcp_enabled {
        return resp::not_found_page();
    }
    cors(resp::ok(&json!({"status": "ok", "server": SERVER_NAME, "version": SERVER_VERSION})))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_texts() {
        assert_eq!(py_repr(&json!("red")), "'red'");
        assert_eq!(py_repr(&json!("it's")), "\"it's\"");
        assert_eq!(py_repr(&json!(5)), "5");
        assert_eq!(py_repr(&Value::Null), "None");
        assert_eq!(py_repr(&json!(["a", 1, true])), "['a', 1, True]");
        assert_eq!(py_repr(&json!({"a": null})), "{'a': None}");
        assert_eq!(
            py_json_dumps(&json!({"agents": [{"id": 1, "name": "señal \"x\""}], "ok": true, "n": null, "f": -6.0})),
            "{\"agents\": [{\"id\": 1, \"name\": \"señal \\\"x\\\"\"}], \"ok\": true, \"n\": null, \"f\": -6.0}"
        );
        assert_eq!(py_json_dumps(&json!({})), "{}");
        let at = DateTime::parse_from_rfc3339("2026-12-07T10:00:00.123456Z").unwrap().with_timezone(&Utc);
        assert_eq!(py_datetime_str(&at), "2026-12-07 10:00:00.123456+00:00");
        let at = DateTime::parse_from_rfc3339("2026-12-07T10:00:00Z").unwrap().with_timezone(&Utc);
        assert_eq!(py_datetime_str(&at), "2026-12-07 10:00:00+00:00");
    }

    #[test]
    fn summaries_keep_only_what_has_content() {
        let layer = json!({"name": "tramos", "table": "tramos", "geometry_kind": "line", "schema": "",
                           "fields": ["id", "tipo"], "filter_fields": [], "field_values": {"tipo": ["a", "b"]},
                           "srid": 25830, "geom_col": "geom", "_db_alias": "main"});
        assert_eq!(
            layer_summary(&layer),
            json!({"name": "tramos", "geometry_kind": "line", "table": "tramos", "srid": 25830,
                   "fields": ["id", "tipo"], "field_values": {"tipo": ["a", "b"]}})
        );
        let steps = steps_summary(&json!({"executed_outputs": [
            {"id": "s1", "name": "spatial.query_layer", "args": {"layer": "x"}, "resolved_args": {}, "ok": true,
             "latency_ms": 12, "error": "", "verification": {"status": "verified"}},
            "noise",
            {"id": "s2", "name": "b", "resolved_args": {"k": 1}, "ok": false, "error": "boom"},
        ]}));
        assert_eq!(
            steps,
            vec![
                json!({"id": "s1", "tool": "spatial.query_layer", "args": {"layer": "x"}, "ok": true,
                       "latency_ms": 12, "verification": "verified"}),
                json!({"id": "s2", "tool": "b", "args": {"k": 1}, "ok": false, "error": "boom"}),
            ]
        );
    }

    #[test]
    fn seven_tools_with_object_schemas() {
        let tools = TOOLS.as_array().unwrap();
        let names: Vec<&str> = tools.iter().map(|tool| tool["name"].as_str().unwrap()).collect();
        assert_eq!(names, TOOL_NAMES);
        assert!(tools.iter().all(|tool| tool["inputSchema"]["type"] == "object"));
    }
}
