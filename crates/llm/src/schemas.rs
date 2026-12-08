//! JSON schemas of the LLM answers (structured outputs).
//!
//! They are sent as `response_format={"type": "json_schema", ...}`. The
//! synthesis one is strict: the model can only return `{"final_text": "..."}`.
//! The plan one cannot be strict, because `args` changes with each tool; even
//! so it fixes the shape of each step and limits `name` to the tools the
//! agent may use, which is where a model makes names up. The validation of
//! `plan_validation` still rules: the schema reduces malformed plans, it does
//! not replace it.

use serde_json::{json, Value};

pub fn synthesis_schema() -> Value {
    json!({
        "type": "object",
        "properties": {"final_text": {"type": "string"}},
        "required": ["final_text"],
        "additionalProperties": false,
    })
}

/// Schema of a plan whose steps can only use `tool_names` (any tool when empty).
pub fn plan_schema<S: AsRef<str>>(tool_names: &[S]) -> Value {
    let mut names: Vec<&str> = tool_names.iter().map(AsRef::as_ref).filter(|name| !name.is_empty()).collect();
    names.sort_unstable();
    names.dedup();

    let mut name_schema = json!({"type": "string"});
    if !names.is_empty() {
        name_schema["enum"] = json!(names);
    }

    // Only the fields the planner decides. The rest (depends_on, on_fail,
    // timeouts, retries) has a default or follows from the plan; offering
    // them here made the model fill them in on every step.
    let tool_step = json!({
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "type": {"type": "string", "enum": ["tool"]},
            "name": name_schema,
            "args": {"type": "object"},
            "required": {"type": "boolean"},
            "can_replan": {"type": "boolean"},
            "hypothesis": {"type": "string"},
            "success_criteria": {"type": "object"},
        },
        "required": ["type", "name", "args"],
    });
    let final_step = json!({
        "type": "object",
        "properties": {"type": {"type": "string", "enum": ["final"]}},
        "required": ["type"],
    });
    json!({
        "type": "object",
        "properties": {
            "steps": {"type": "array", "items": {"anyOf": [tool_step, final_step]}},
        },
        "required": ["steps"],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_schema_limits_tool_names_to_the_allowlist() {
        let schema = plan_schema(&["spatial.nearby", "spatial.query_layer", "spatial.nearby"]);
        let tool_step = &schema["properties"]["steps"]["items"]["anyOf"][0];
        assert_eq!(tool_step["properties"]["name"]["enum"], json!(["spatial.nearby", "spatial.query_layer"]));
        // Without allowlist there is no restriction (an empty enum would admit no tool).
        let open = plan_schema::<&str>(&[]);
        assert!(open["properties"]["steps"]["items"]["anyOf"][0]["properties"]["name"].get("enum").is_none());
    }

    #[test]
    fn plan_schema_offers_only_what_the_planner_decides() {
        let schema = plan_schema(&["spatial.nearby"]);
        let props = schema["properties"]["steps"]["items"]["anyOf"][0]["properties"].as_object().unwrap();
        let keys: Vec<&str> = props.keys().map(String::as_str).collect();
        assert_eq!(keys, ["id", "type", "name", "args", "required", "can_replan", "hypothesis", "success_criteria"]);
    }
}
