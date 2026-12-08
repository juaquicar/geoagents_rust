//! Planner. Port of agents_llm/planner.py.
//!
//! Builds the prompts (rules, tools, examples, layers and agent in the system
//! prompt, which providers cache; the request in the user prompt), asks the
//! LLM for a plan and validates and normalizes it.

use anyhow::{bail, Result};
use geoagents_common::introspection::export_gis_layers_catalog;
use geoagents_common::models::{Agent, Run};
use geoagents_common::util::{truncate_chars, truthy};
use geoagents_common::Ctx;
use serde_json::{json, Value};

use crate::canonical_plans::CANONICAL_PLANNER_EXAMPLES;
use crate::client::{chat_completion_json, ChatRequest};
use crate::heuristics::build_planner_heuristics;
use crate::plan_postprocessor::normalize_plan;
use crate::plan_validation::{validate_plan, validate_plan_gis_references};
use crate::pyfmt::{dumps_compact, py_str};
use crate::schemas::plan_schema;

/// Character for character the prompt of the Python version (used trimmed).
pub const PLANNER_SYSTEM_PROMPT: &str = include_str!("prompts/planner_system.txt");

/// Verification criterion recommended per tool: it goes in the "verify" line
/// of the catalog the planner sees, and it is the default `success_criteria`.
pub fn tool_verify_hint(tool: &str) -> Option<Value> {
    let non_empty = |path: &str| json!({"path": path, "non_empty": true});
    let equals = |path: &str, value: bool| json!({"path": path, "equals": value});
    let positive = |path: &str| json!({"path": path, "gt": 0});
    Some(match tool {
        "spatial.query_layer" => non_empty("data.items"),
        "spatial.summary" => non_empty("data.layers"),
        "spatial.network_trace" => equals("data.path_found", true),
        "spatial.route_cost" => positive("data.total_cost"),
        "spatial.aggregate" => non_empty("data.groups"),
        "spatial.dissolve" => non_empty("data.dissolved_features"),
        "spatial.count_within" => non_empty("data.items"),
        "spatial.spatial_join" => non_empty("data.items"),
        "spatial.clip" => non_empty("data.items"),
        "spatial.difference" => positive("data.difference_area_m2"),
        "spatial.grid_stats" => non_empty("data.cells"),
        "spatial.cluster_dbscan" => positive("data.cluster_count"),
        "spatial.centroid" => non_empty("data.items"),
        "spatial.convex_hull" => positive("data.hull_area_m2"),
        "spatial.voronoi" => positive("data.polygon_count"),
        "spatial.measure" => non_empty("data.totals"),
        "spatial.overlay" => equals("data.is_empty", false),
        "spatial.nearest_neighbor" => positive("data.pair_count"),
        "spatial.within_distance" => positive("data.total_within_distance"),
        "spatial.topology_check" => equals("data.is_topologically_clean", true),
        _ => return None,
    })
}

/// Warnings that do not follow from the schema of the tool.
pub fn tool_planner_note(tool: &str) -> Option<&'static str> {
    Some(match tool {
        "spatial.query_layer" => {
            "Results are in data.items (not data.features); every item has lon and lat (centroid): \
             use them for coordinates, never table fields. bbox is optional: omit it when looking up \
             by id or attribute. Filter values are scalars or lists of scalars; operator objects \
             like {\"gt\": 5} are not supported."
        }
        "spatial.buffer" => {
            "source_point and source_layer+source_id are mutually exclusive: a point source uses \
             source_point, a layer feature uses source_layer+source_id."
        }
        "spatial.route_cost" => {
            "The cost is in data.total_cost (there is no data.cost). {\"path\": \"data.path_found\", \
             \"equals\": true} also verifies that a route exists."
        }
        "spatial.summary" => "Verify with data.layers, not data.count_total.",
        "spatial.measure" => "With group_by, verify with {\"path\": \"data.groups\", \"non_empty\": true}.",
        "spatial.voronoi" => "Point layers only.",
        "spatial.cluster_dbscan" => "cluster_id -1 means noise; cluster_count counts real clusters.",
        "spatial.count_within" => "source_layer is the container (polygons); target_layer is what gets counted.",
        "spatial.overlay" => "Pass bbox to bound the computation.",
        "spatial.topology_check" => "check_overlaps=true is expensive on large layers: use it with bbox.",
        _ => return None,
    })
}

fn same_keys(props: &serde_json::Map<String, Value>, keys: &[&str]) -> bool {
    props.len() == keys.len() && keys.iter().all(|key| props.contains_key(*key))
}

fn required_names(schema: &Value) -> Vec<&str> {
    schema.get("required").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).collect()
}

/// Type of an argument in one line: 'bbox', '[string]', 'a|b', '{field*: string}'...
fn arg_type(schema: &Value) -> String {
    if !schema.is_object() {
        return "any".to_string();
    }
    if let Some(options) = schema.get("enum").filter(|v| truthy(v)).and_then(Value::as_array) {
        return options.iter().map(py_str).collect::<Vec<_>>().join("|");
    }
    let kind = match schema.get("type").filter(|v| truthy(v)) {
        Some(Value::Array(kinds)) => kinds.iter().map(py_str).collect::<Vec<_>>().join("|"),
        Some(kind) => py_str(kind),
        None => "any".to_string(),
    };
    if kind == "array" {
        return format!("[{}]", arg_type(schema.get("items").filter(|v| truthy(v)).unwrap_or(&json!({}))));
    }
    if let Some(props) = schema.get("properties").and_then(Value::as_object).filter(|props| !props.is_empty()) {
        if kind == "object" {
            if same_keys(props, &["west", "south", "east", "north"]) {
                return "bbox".to_string();
            }
            if same_keys(props, &["lon", "lat"]) {
                return "point".to_string();
            }
            let required = required_names(schema);
            let inner: Vec<String> = props
                .iter()
                .map(|(name, sub)| {
                    format!("{name}{}: {}", if required.contains(&name.as_str()) { "*" } else { "" }, arg_type(sub))
                })
                .collect();
            return format!("{{{}}}", inner.join(", "));
        }
    }
    kind
}

/// Tool catalog as text: one line per argument instead of the full JSON
/// Schema, which repeated the definition of bbox in every tool.
pub fn render_tools_catalog(tools_catalog: &[Value]) -> String {
    let mut blocks: Vec<String> = Vec::new();
    for tool in tools_catalog {
        let name = tool.get("name").and_then(Value::as_str).unwrap_or("");
        let description = tool.get("description").and_then(Value::as_str).unwrap_or("").trim();
        let mut lines = vec![format!("### {name}"), description.to_string()];

        let empty = json!({});
        let schema = tool.get("input_schema").unwrap_or(&empty);
        let required = required_names(schema);
        for (arg, sub) in schema.get("properties").and_then(Value::as_object).into_iter().flatten() {
            let line =
                format!("- {arg}{} ({})", if required.contains(&arg.as_str()) { "*" } else { "" }, arg_type(sub));
            let description = sub.get("description").and_then(Value::as_str).unwrap_or("").trim();
            lines.push(if description.is_empty() { line } else { format!("{line}: {description}") });
        }
        if let Some(note) = tool_planner_note(name) {
            lines.push(format!("note: {note}"));
        }
        if let Some(hint) = tool_verify_hint(name) {
            lines.push(format!("verify: {}", dumps_compact(&hint)));
        }
        lines.retain(|line| !line.is_empty());
        blocks.push(lines.join("\n"));
    }
    blocks.join("\n\n")
}

/// One compact JSON line per layer, with the fields the planner needs.
pub fn render_layers_catalog(layers: &[Value]) -> String {
    const KEYS: [&str; 6] = ["name", "id_col", "geometry_kind", "fields", "filter_fields", "field_values"];
    let is_blank = |value: &Value| match value {
        Value::Null => true,
        Value::String(text) => text.is_empty(),
        Value::Array(items) => items.is_empty(),
        _ => false,
    };
    layers
        .iter()
        .map(|layer| {
            let line: serde_json::Map<String, Value> = KEYS
                .iter()
                .filter_map(|key| layer.get(*key).filter(|value| !is_blank(value)).map(|v| (key.to_string(), v.clone())))
                .collect();
            dumps_compact(&Value::Object(line))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// One compact JSON line per example: `{"goal": ..., "plan": {"steps": [...]}}`.
pub fn render_examples(examples: &[Value]) -> String {
    examples
        .iter()
        .map(|example| {
            let steps = example.pointer("/output/steps").cloned().unwrap_or_else(|| json!([]));
            let goal = example.pointer("/input/goal").cloned().unwrap_or_else(|| json!(""));
            dumps_compact(&json!({"goal": goal, "plan": {"steps": steps}}))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The examples whose tool steps are all allowed (every example without an allowlist).
pub fn filter_planner_examples_by_allowlist(examples: &[Value], allowlist: &[String]) -> Vec<Value> {
    if allowlist.is_empty() {
        return examples.to_vec();
    }
    let allowed = |step: &Value| {
        step.get("type").and_then(Value::as_str) != Some("tool")
            || step.get("name").and_then(Value::as_str).is_some_and(|name| allowlist.iter().any(|a| a == name))
    };
    examples
        .iter()
        .filter(|example| {
            example.pointer("/output/steps").and_then(Value::as_array).into_iter().flatten().all(allowed)
        })
        .cloned()
        .collect()
}

/// Planner rules plus everything that does not change between requests of
/// the same agent: tools, examples, layers and instructions of the agent. As
/// it goes in the system prompt, the providers cache it whole.
///
/// The layers are the ones of `ctx` (its agent, or the global catalog).
pub fn build_planner_system_prompt(ctx: &Ctx, agent: &Agent) -> String {
    let allowlist = agent.allowlist();
    let examples = filter_planner_examples_by_allowlist(&CANONICAL_PLANNER_EXAMPLES, &allowlist);
    let sections = [
        PLANNER_SYSTEM_PROMPT.trim().to_string(),
        format!(
            "## Tools\n`*` marks a required argument. bbox = {{west, south, east, north}} in WGS84. \
             point = {{lon, lat}}.\n\n{}",
            render_tools_catalog(&ctx.app.registry.export_catalog(&allowlist))
        ),
        format!(
            "## Examples\nAll examples assume map_context = \
             {{\"bbox\":{{\"west\":-6.06,\"south\":37.32,\"east\":-6.05,\"north\":37.33}},\"zoom\":18}}.\n{}",
            render_examples(&examples)
        ),
        format!("## Layers\n{}", render_layers_catalog(&export_gis_layers_catalog(ctx, true))),
        format!(
            "## Agent\n{}",
            dumps_compact(&json!({
                "name": agent.name,
                "profile": agent.profile,
                "instructions": agent.system_prompt,
            }))
        ),
    ];
    sections.join("\n\n")
}

#[derive(sqlx::FromRow)]
struct PreviousRun {
    id: i64,
    status: String,
    input_json: Value,
    output_json: Value,
    error: String,
    final_text: String,
}

/// Condensed history of the previous runs of the same session (None if there is none).
///
/// The last five finished runs, oldest first. Failed ones are included so
/// that the planner does not repeat strategies that already failed in the
/// conversation.
pub async fn build_session_context(ctx: &Ctx, run: &Run) -> Option<Vec<Value>> {
    if run.session_id.is_empty() {
        return None;
    }
    let previous: Vec<PreviousRun> = sqlx::query_as(
        "SELECT id, status, input_json, output_json, error, final_text FROM runs \
         WHERE agent_id = $1 AND session_id = $2 AND status IN ('succeeded', 'failed') AND id <> $3 \
         ORDER BY created_at DESC, id DESC LIMIT 5",
    )
    .bind(run.agent_id)
    .bind(&run.session_id)
    .bind(run.id)
    .fetch_all(ctx.db())
    .await
    .ok()?;

    let history: Vec<Value> = previous
        .into_iter()
        .rev()
        .map(|prev| {
            let succeeded = prev.status == "succeeded";
            let mut entry = json!({
                "run_id": prev.id,
                "goal": prev.input_json.get("goal").cloned().unwrap_or_else(|| json!("")),
                "ok": succeeded,
            });
            let executed = prev.output_json.get("executed_outputs").and_then(Value::as_array);
            let tools = |only_ok: bool| -> Vec<Value> {
                executed
                    .into_iter()
                    .flatten()
                    .filter(|step| step.get("type").and_then(Value::as_str) == Some("tool"))
                    .filter(|step| !only_ok || step.get("ok").is_some_and(truthy))
                    .map(|step| step.get("name").cloned().unwrap_or(Value::Null))
                    .collect()
            };
            if succeeded {
                entry["final_text"] = json!(truncate_chars(&prev.final_text, 500));
                let tools_used = tools(true);
                if !tools_used.is_empty() {
                    entry["tools_used"] = Value::Array(tools_used);
                }
            } else {
                let tools_tried = tools(false);
                if !tools_tried.is_empty() {
                    entry["tools_tried"] = Value::Array(tools_tried);
                }
                let error = prev.error.trim();
                if !error.is_empty() {
                    entry["error"] = json!(truncate_chars(error, 200));
                }
            }
            entry
        })
        .collect();
    (!history.is_empty()).then_some(history)
}

/// What is specific to each request; what is stable goes in the system prompt.
pub async fn build_planner_user_prompt(
    ctx: &Ctx,
    run: &Run,
    agent: &Agent,
    payload: &Value,
    execution_context: Option<&Value>,
) -> String {
    let mut extra = json!({
        "heuristics": build_planner_heuristics(ctx, agent, payload).await,
        "map_context": payload.get("map_context").cloned().unwrap_or_else(|| json!({})),
    });
    if let Some(session_context) = build_session_context(ctx, run).await {
        extra["session_context"] = Value::Array(session_context);
    }
    if let Some(execution_context) = execution_context.filter(|context| truthy(context)) {
        extra["execution_context"] = execution_context.clone();
    }
    extra["goal"] = payload.get("goal").cloned().unwrap_or_else(|| json!(""));
    // Compact JSON: indentation adds nothing for the model and costs tokens.
    dumps_compact(&extra)
}

/// A step without `success_criteria` is verified with the criterion of its
/// tool. The planner only writes one when it wants to check something else,
/// and so it spends no output tokens repeating the usual one.
pub fn apply_default_success_criteria(mut plan: Value) -> Value {
    for step in plan.get_mut("steps").and_then(Value::as_array_mut).into_iter().flatten() {
        if step.get("type").and_then(Value::as_str) != Some("tool")
            || step.get("success_criteria").is_some_and(truthy)
        {
            continue;
        }
        if let Some(hint) = step.get("name").and_then(Value::as_str).and_then(tool_verify_hint) {
            step["success_criteria"] = hint;
        }
    }
    plan
}

/// Asks the LLM for a plan and validates / normalizes it.
/// `ctx.agent` must be the agent of the run. Returns `{"steps": [...], "_meta": {...}}`.
pub async fn plan_run(
    ctx: &Ctx,
    run: &Run,
    agent: &Agent,
    payload: &Value,
    execution_context: Option<&Value>,
) -> Result<Value> {
    let user_prompt = build_planner_user_prompt(ctx, run, agent, payload, execution_context).await;
    let system_prompt = build_planner_system_prompt(ctx, agent);
    let allowlist = agent.allowlist();
    let schema = plan_schema(&allowlist);

    let raw_result = chat_completion_json(
        ctx,
        ChatRequest {
            temperature: 0.1,
            json_schema: Some(&schema),
            schema_name: "plan",
            ..ChatRequest::new(&system_prompt, &user_prompt)
        },
    )
    .await?;

    // The copy keeps what the LLM returned as it is (raw_plan of _meta).
    let validated_result = apply_default_success_criteria(validate_plan(raw_result.clone())?);
    let gis_layers_catalog = export_gis_layers_catalog(ctx, false);

    let normalized_result = normalize_plan(&validated_result, payload, &agent.profile, &gis_layers_catalog);
    let normalized_result = validate_plan(normalized_result)?;

    let steps = normalized_result.get("steps").cloned().unwrap_or_else(|| json!([]));
    if !allowlist.is_empty() {
        for (i, step) in steps.as_array().into_iter().flatten().enumerate() {
            if step.get("type").and_then(Value::as_str) != Some("tool") {
                continue;
            }
            let name = step.get("name").map(py_str).unwrap_or_else(|| "None".into());
            if !allowlist.contains(&name) {
                bail!("Planner proposed a non-allowed tool at step {i}: {name}");
            }
        }
    }
    validate_plan_gis_references(&normalized_result, &gis_layers_catalog)?;

    Ok(json!({
        "steps": steps,
        "_meta": {
            "raw_plan": raw_result,
            "validated_plan": validated_result,
            "normalized_plan": normalized_result,
            "execution_context": execution_context.filter(|context| truthy(context)).cloned().unwrap_or_else(|| json!({})),
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_without_criteria_gets_the_one_of_its_tool() {
        let plan = json!({"steps": [
            {"id": "s1", "type": "tool", "name": "spatial.query_layer", "args": {"layer": "tramos"}},
            {"id": "s2", "type": "tool", "name": "spatial.route_cost", "args": {},
             "success_criteria": {"path": "data.path_found", "equals": true}},
            {"id": "s3", "type": "tool", "name": "spatial.nearby", "args": {}},
            {"type": "final"},
        ]});
        let plan = apply_default_success_criteria(plan);
        let steps = plan["steps"].as_array().unwrap();
        assert_eq!(steps[0]["success_criteria"], json!({"path": "data.items", "non_empty": true}));
        // The criterion the planner writes is respected; a tool without a usual one stays without.
        assert_eq!(steps[1]["success_criteria"], json!({"path": "data.path_found", "equals": true}));
        assert!(steps[2].get("success_criteria").is_none());
    }

    #[test]
    fn argument_types_in_one_line() {
        assert_eq!(arg_type(&json!("x")), "any");
        assert_eq!(arg_type(&json!({"type": "string", "enum": ["a", "b"]})), "a|b");
        assert_eq!(arg_type(&json!({"type": ["string", "integer"]})), "string|integer");
        assert_eq!(arg_type(&json!({"type": "array", "items": {"type": "string"}})), "[string]");
        assert_eq!(arg_type(&json!({"type": "array"})), "[any]");
        let bbox = json!({"type": "object", "properties": {"west": {}, "south": {}, "east": {}, "north": {}}});
        assert_eq!(arg_type(&bbox), "bbox");
        assert_eq!(arg_type(&json!({"type": "object", "properties": {"lon": {}, "lat": {}}})), "point");
        assert_eq!(
            arg_type(&json!({
                "type": "object",
                "properties": {"field": {"type": "string"}, "func": {"enum": ["sum", "avg"]}},
                "required": ["field"],
            })),
            "{field*: string, func: sum|avg}"
        );
        assert_eq!(arg_type(&json!({"type": "object"})), "object");
    }

    #[test]
    fn examples_follow_the_allowlist() {
        let all = filter_planner_examples_by_allowlist(&CANONICAL_PLANNER_EXAMPLES, &[]);
        assert_eq!(all.len(), 12);
        let allowlist = vec!["spatial.query_layer".to_string(), "spatial.summary".to_string()];
        let names: Vec<&str> = filter_planner_examples_by_allowlist(&CANONICAL_PLANNER_EXAMPLES, &allowlist)
            .iter()
            .map(|example| example["name"].as_str().unwrap())
            .collect::<Vec<_>>()
            .into_iter()
            .map(|name| match name {
                "canonical_spatial_inventory" => "inventory",
                "canonical_simple_layer_query" => "query",
                "canonical_network_inventory_no_route" => "network_inventory",
                other => panic!("unexpected example {other}"),
            })
            .collect();
        assert_eq!(names, ["inventory", "query", "network_inventory"]);
    }

    #[test]
    fn layers_are_rendered_without_blank_fields() {
        let layers = vec![json!({
            "name": "tramos", "table": "tramos", "id_col": "id", "geometry_kind": "line", "fields": ["tipo"],
            "filter_fields": [], "geom_family": null, "field_values": {"tipo": ["A", "B"]},
        })];
        assert_eq!(
            render_layers_catalog(&layers),
            r#"{"name":"tramos","id_col":"id","geometry_kind":"line","fields":["tipo"],"field_values":{"tipo":["A","B"]}}"#
        );
    }
}
