//! Tool contract, registry and execution.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use serde_json::{json, Value};

use crate::ctx::Ctx;
use crate::gis::GisError;
use crate::steps::log_step;
use crate::JsonMap;

#[derive(Debug, Clone, PartialEq)]
pub struct ToolResult {
    pub ok: bool,
    /// Always a JSON object.
    pub data: Value,
    pub error: String,
}

impl ToolResult {
    pub fn ok(data: Value) -> ToolResult {
        ToolResult { ok: true, data, error: String::new() }
    }

    pub fn err(error: impl Into<String>) -> ToolResult {
        ToolResult { ok: false, data: json!({}), error: error.into() }
    }

    pub fn to_json(&self) -> Value {
        json!({"ok": self.ok, "data": self.data, "error": self.error})
    }
}

/// A tool: unique name like `spatial.query_layer`, description and a simple
/// JSON-schema-like `input_schema` (`{"type":"object","properties":{...},"required":[...]}`).
#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    fn input_schema(&self) -> Value;

    /// Runs the tool. An `Err` becomes a failed `ToolResult` with its message
    /// (what an exception is in the Python version).
    async fn invoke(&self, ctx: &Ctx, args: &JsonMap) -> anyhow::Result<ToolResult>;
}

/// Basic validation of the arguments against `input_schema`: required fields
/// and the type of the top-level properties. Returns the error, if any.
pub fn validate_args(schema: &Value, args: &Value) -> Option<String> {
    let Some(args) = args.as_object() else {
        return Some("args must be an object".to_string());
    };
    if let Some(required) = schema.get("required").and_then(Value::as_array) {
        for key in required.iter().filter_map(Value::as_str) {
            if !args.contains_key(key) {
                return Some(format!("missing required field: {key}"));
            }
        }
    }
    let Some(props) = schema.get("properties").and_then(Value::as_object) else {
        return None;
    };
    for (key, spec) in props {
        let Some(value) = args.get(key) else { continue };
        let Some(kind) = spec.get("type").and_then(Value::as_str) else { continue };
        // As in Python, a boolean passes as integer and number.
        let ok = match kind {
            "string" => value.is_string(),
            "number" => value.is_number() || value.is_boolean(),
            "integer" => value.is_i64() || value.is_u64() || value.is_boolean(),
            "boolean" => value.is_boolean(),
            "object" => value.is_object(),
            "array" => value.is_array(),
            _ => true,
        };
        if !ok {
            return Some(format!("field '{key}' must be {kind}"));
        }
    }
    None
}

#[derive(Default, Clone)]
pub struct Registry {
    tools: BTreeMap<&'static str, Arc<dyn Tool>>,
}

impl Registry {
    pub fn new() -> Registry {
        let mut registry = Registry::default();
        registry.register(PingTool);
        registry.register(NowTool);
        registry
    }

    /// Panics on a duplicated name: it is a programming error.
    pub fn register<T: Tool + 'static>(&mut self, tool: T) {
        let name = tool.name();
        assert!(!name.is_empty(), "Tool must have name");
        assert!(!self.tools.contains_key(name), "Tool already registered: {name}");
        self.tools.insert(name, Arc::new(tool));
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).cloned()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tools.contains_key(name)
    }

    /// Tools sorted by name.
    pub fn list(&self) -> Vec<Arc<dyn Tool>> {
        self.tools.values().cloned().collect()
    }

    pub fn names(&self) -> Vec<String> {
        self.tools.keys().map(|name| name.to_string()).collect()
    }

    /// Serializable catalog of the registered tools: `[{name, description,
    /// input_schema}]`. With a non-empty `tool_names`, only those.
    pub fn export_catalog(&self, tool_names: &[String]) -> Vec<Value> {
        self.tools
            .values()
            .filter(|tool| tool_names.is_empty() || tool_names.iter().any(|n| n == tool.name()))
            .map(|tool| {
                json!({
                    "name": tool.name(),
                    "description": tool.description(),
                    "input_schema": tool.input_schema(),
                })
            })
            .collect()
    }
}

/// True if PostgreSQL cancelled the query (SQLSTATE 57014).
fn is_query_cancelled(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        if let Some(gis) = cause.downcast_ref::<GisError>() {
            return gis.code.as_deref() == Some("57014");
        }
        if let Some(sqlx::Error::Database(db)) = cause.downcast_ref::<sqlx::Error>() {
            return db.code().as_deref() == Some("57014");
        }
        false
    })
}

/// Runs a tool without recording anything: validates the arguments and turns
/// errors into a failed result. With `timeout_s > 0`, the GIS queries of the
/// tool are cancelled in PostgreSQL when the time runs out.
pub async fn call_tool(ctx: &Ctx, tool_name: &str, args: &Value, timeout_s: f64) -> ToolResult {
    let Some(tool) = ctx.app.registry.get(tool_name) else {
        return ToolResult::err(format!("Tool not found: {tool_name}"));
    };
    if let Some(err) = validate_args(&tool.input_schema(), args) {
        return ToolResult::err(err);
    }
    let step_ctx = ctx.with_step_timeout(timeout_s);
    let args = args.as_object().expect("validated as object");
    match tool.invoke(&step_ctx, args).await {
        Ok(result) => result,
        Err(err) => {
            let mut error = format!("{err:#}");
            if is_query_cancelled(&err) {
                // The server text depends on its language (lc_messages); it is
                // labelled by SQLSTATE so that the runner recognises it.
                let label = if timeout_s > 0.0 { "step timeout exceeded" } else { "statement timeout" };
                error = format!("{label}: {error}");
            }
            ToolResult::err(error)
        }
    }
}

/// Runs a tool of a run: validates, measures latency and records a
/// `RunStep(kind='tool')`. Returns the result and the latency in ms.
pub async fn invoke_tool(
    ctx: &Ctx,
    run_id: i64,
    tool_name: &str,
    args: &Value,
    timeout_s: f64,
) -> anyhow::Result<(ToolResult, i64)> {
    let Some(tool) = ctx.app.registry.get(tool_name) else {
        anyhow::bail!("Tool not found: {tool_name}");
    };
    if let Some(err) = validate_args(&tool.input_schema(), args) {
        log_step(ctx.db(), run_id, "tool", tool_name, json!({"args": args}), json!({}), 0, &err).await?;
        return Ok((ToolResult::err(err), 0));
    }
    let started = Instant::now();
    let result = call_tool(ctx, tool_name, args, timeout_s).await;
    let latency_ms = crate::util::elapsed_ms(started);
    log_step(
        ctx.db(),
        run_id,
        "tool",
        tool_name,
        json!({"args": args}),
        result.to_json(),
        latency_ms,
        if result.ok { "" } else { &result.error },
    )
    .await?;
    Ok((result, latency_ms))
}

// ── utils.* ────────────────────────────────────────────────────────────────

pub struct PingTool;

#[async_trait]
impl Tool for PingTool {
    fn name(&self) -> &'static str {
        "utils.ping"
    }
    fn description(&self) -> &'static str {
        "Returns pong with the given message."
    }
    fn input_schema(&self) -> Value {
        json!({"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]})
    }
    async fn invoke(&self, _ctx: &Ctx, args: &JsonMap) -> anyhow::Result<ToolResult> {
        Ok(ToolResult::ok(json!({"pong": args.get("message").cloned().unwrap_or(Value::Null)})))
    }
}

pub struct NowTool;

#[async_trait]
impl Tool for NowTool {
    fn name(&self) -> &'static str {
        "utils.now"
    }
    fn description(&self) -> &'static str {
        "Returns the current date/time (ISO)."
    }
    fn input_schema(&self) -> Value {
        json!({"type": "object", "properties": {}, "required": []})
    }
    async fn invoke(&self, _ctx: &Ctx, _args: &JsonMap) -> anyhow::Result<ToolResult> {
        Ok(ToolResult::ok(json!({"now": chrono::Utc::now().to_rfc3339()})))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_required_and_types() {
        let schema = json!({
            "type": "object",
            "properties": {"layer": {"type": "string"}, "limit": {"type": "integer"}, "r": {"type": "number"}},
            "required": ["layer"],
        });
        assert_eq!(validate_args(&schema, &json!([])), Some("args must be an object".into()));
        assert_eq!(validate_args(&schema, &json!({})), Some("missing required field: layer".into()));
        assert_eq!(validate_args(&schema, &json!({"layer": 3})), Some("field 'layer' must be string".into()));
        assert_eq!(
            validate_args(&schema, &json!({"layer": "a", "limit": 2.5})),
            Some("field 'limit' must be integer".into())
        );
        assert_eq!(validate_args(&schema, &json!({"layer": "a", "limit": 2, "r": 1.5, "x": [1]})), None);
        assert_eq!(validate_args(&schema, &json!({"layer": "a", "limit": true})), None);
    }

    #[test]
    fn registry_lists_sorted_and_filters() {
        let registry = Registry::new();
        assert_eq!(registry.names(), vec!["utils.now", "utils.ping"]);
        let catalog = registry.export_catalog(&["utils.ping".to_string()]);
        assert_eq!(catalog.len(), 1);
        assert_eq!(catalog[0]["name"], "utils.ping");
    }
}
