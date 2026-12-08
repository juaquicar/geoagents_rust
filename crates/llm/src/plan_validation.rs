//! Validation of the plan the LLM returns: shape of the steps, defaults,
//! dependencies between steps and references to GIS layers.

use std::collections::{HashMap, HashSet};

use anyhow::{bail, Result};
use geoagents_common::util::truthy;
use geoagents_common::JsonMap;
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{json, Value};

use crate::pyfmt::{as_number, is_int, py_str, py_str_opt};

static STEP_REF: Lazy<Regex> = Lazy::new(|| Regex::new(r"\$step:([a-zA-Z0-9_\-]+)\.").expect("valid regex"));

const SUPPORTED_OPS: [&str; 8] = ["equals", "gt", "gte", "lt", "lte", "exists", "non_empty", "in"];

/// Fields that only make sense on a tool step.
const TOOL_ONLY_FIELDS: [&str; 10] = [
    "required",
    "depends_on",
    "on_fail",
    "hypothesis",
    "verification_target",
    "success_criteria",
    "timeout_s",
    "max_retries",
    "retry_backoff_s",
    "can_replan",
];

fn is_tool(step: &Value) -> bool {
    step.get("type").and_then(Value::as_str) == Some("tool")
}

/// Key to compare step ids (texts in practice).
fn id_key(id: &Value) -> String {
    match id {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn step_id(step: &Value) -> String {
    step.get("id").map(id_key).unwrap_or_default()
}

fn depends_on(step: &Value) -> Vec<Value> {
    step.get("depends_on").and_then(Value::as_array).cloned().unwrap_or_default()
}

/// Ids of the steps referenced through `$step:ID.xxx` in the arguments, in
/// order of appearance.
pub fn extract_step_refs_from_args(args: &Value) -> Vec<String> {
    fn scan(text: &str, refs: &mut Vec<String>) {
        for found in STEP_REF.captures_iter(text) {
            let id = found[1].to_string();
            if !refs.contains(&id) {
                refs.push(id);
            }
        }
    }
    fn walk(value: &Value, refs: &mut Vec<String>) {
        match value {
            Value::String(text) => scan(text, refs),
            Value::Array(items) => items.iter().for_each(|item| walk(item, refs)),
            Value::Object(map) => {
                for (key, item) in map {
                    scan(key, refs);
                    walk(item, refs);
                }
            }
            _ => {}
        }
    }
    let mut refs = Vec::new();
    walk(args, &mut refs);
    refs
}

fn normalize_success_criteria(criteria: Option<&Value>) -> Result<Value> {
    let criteria = match criteria {
        None | Some(Value::Null) => return Ok(json!({})),
        Some(Value::Object(map)) => map,
        Some(_) => bail!("Planner success_criteria must be an object"),
    };
    let path = criteria.get("path").filter(|v| !v.is_null());
    if path.is_some_and(|p| !p.is_string()) {
        bail!("Planner success_criteria.path must be a string");
    }
    let present_ops = SUPPORTED_OPS.iter().filter(|op| criteria.contains_key(**op)).count();
    if !criteria.is_empty() && !path.is_some_and(truthy) {
        bail!("Planner success_criteria requires path when operators are present");
    }
    if present_ops > 1 {
        bail!("Planner success_criteria supports only one operator per step");
    }
    Ok(Value::Object(criteria.clone()))
}

/// `step.get(key, 0) or 0`, which must be a non-negative number (an integer
/// when `integer`).
fn non_negative(step: &JsonMap, key: &str, integer: bool, i: usize) -> Result<Value> {
    let value = step.get(key).filter(|v| truthy(v)).cloned().unwrap_or(json!(0));
    let valid = if integer { is_int(&value) } else { value.is_number() || value.is_boolean() };
    if !valid || as_number(&value).is_some_and(|n| n < 0.0) {
        bail!("Planner tool step {i} has invalid {key}");
    }
    Ok(value)
}

fn validate_tool_step(step: &mut JsonMap, i: usize) -> Result<()> {
    if !step.get("id").is_some_and(truthy) {
        step.insert("id".into(), json!(format!("s{}", i + 1)));
    }
    if !step.get("name").is_some_and(truthy) {
        bail!("Planner tool step {i} missing name");
    }
    if !step.contains_key("args") {
        step.insert("args".into(), json!({}));
    }
    if !step["args"].is_object() {
        bail!("Planner tool step {i} args must be an object");
    }

    if !step.contains_key("required") {
        step.insert("required".into(), json!(true));
    }
    if !step.contains_key("depends_on") {
        step.insert("depends_on".into(), json!([]));
    }
    if !step["depends_on"].is_array() {
        bail!("Planner tool step {i} has invalid depends_on");
    }

    if !step.contains_key("on_fail") {
        let on_fail = if truthy(&step["required"]) { "abort" } else { "continue" };
        step.insert("on_fail".into(), json!(on_fail));
    }
    if !matches!(step["on_fail"].as_str(), Some("abort" | "continue")) {
        bail!("Planner tool step {i} has invalid on_fail");
    }

    for key in ["hypothesis", "verification_target"] {
        if step.get(key).is_some_and(|v| !v.is_null() && !v.is_string()) {
            bail!("Planner tool step {i} has invalid {key}");
        }
    }

    let criteria = normalize_success_criteria(step.get("success_criteria"))?;
    step.insert("success_criteria".into(), criteria);

    let timeout_s = non_negative(step, "timeout_s", false, i)?;
    let max_retries = non_negative(step, "max_retries", true, i)?;
    let retry_backoff_s = non_negative(step, "retry_backoff_s", false, i)?;
    step.insert("timeout_s".into(), timeout_s);
    step.insert("max_retries".into(), max_retries);
    step.insert("retry_backoff_s".into(), retry_backoff_s);
    let can_replan = step.get("can_replan").is_some_and(truthy);
    step.insert("can_replan".into(), json!(can_replan));
    Ok(())
}

/// Reorders the tool steps by their `depends_on` (Kahn's algorithm). The
/// steps that are not tools stay at the end. Without forward dependencies the
/// original order is kept; with a cycle too, and validation fails later.
fn toposort_steps(steps: Vec<Value>) -> Vec<Value> {
    let tool_ids: Vec<String> = steps.iter().filter(|s| is_tool(s)).map(step_id).collect();
    if tool_ids.is_empty() {
        return steps;
    }

    let mut in_degree: HashMap<&str, usize> = tool_ids.iter().map(|id| (id.as_str(), 0)).collect();
    let mut children: HashMap<&str, Vec<&str>> = tool_ids.iter().map(|id| (id.as_str(), Vec::new())).collect();
    let deps: Vec<(String, Vec<String>)> = steps
        .iter()
        .filter(|s| is_tool(s))
        .map(|s| (step_id(s), depends_on(s).iter().map(id_key).collect()))
        .collect();
    for (id, step_deps) in &deps {
        for dep in step_deps {
            if in_degree.contains_key(dep.as_str()) {
                *in_degree.get_mut(id.as_str()).expect("known id") += 1;
                children.get_mut(dep.as_str()).expect("known id").push(id.as_str());
            }
        }
    }

    // The queue starts with the steps without dependencies, in their order.
    let mut queue: std::collections::VecDeque<&str> =
        tool_ids.iter().map(String::as_str).filter(|id| in_degree[id] == 0).collect();
    let mut sorted_ids: Vec<String> = Vec::new();
    while let Some(node) = queue.pop_front() {
        sorted_ids.push(node.to_string());
        for child in children[node].clone() {
            let degree = in_degree.get_mut(child).expect("known id");
            *degree -= 1;
            if *degree == 0 {
                queue.push_back(child);
            }
        }
    }
    if sorted_ids.len() != tool_ids.len() {
        return steps;
    }

    let (tools, others): (Vec<Value>, Vec<Value>) = steps.into_iter().partition(is_tool);
    // With duplicated ids the last step wins, as in a dict by id.
    let mut by_id: HashMap<String, Value> = tools.into_iter().map(|s| (step_id(&s), s)).collect();
    let mut sorted: Vec<Value> = sorted_ids.iter().filter_map(|id| by_id.remove(id)).collect();
    sorted.extend(others);
    sorted
}

/// Checks the plan and completes the defaults of its steps: `id`, `args`,
/// `required`, `depends_on` (also inferred from the `$step:` references),
/// `on_fail`, `success_criteria`, timeouts and retries. Tool steps are sorted
/// by dependencies and the plan must end with a `final` step.
pub fn validate_plan(mut plan: Value) -> Result<Value> {
    let Some(mut steps) =
        plan.get_mut("steps").and_then(Value::as_array_mut).map(std::mem::take).filter(|s| !s.is_empty())
    else {
        bail!("Planner returned invalid or empty steps");
    };

    for (i, step) in steps.iter_mut().enumerate() {
        let Some(step) = step.as_object_mut() else {
            bail!("Planner step {i} is not an object");
        };
        match step.get("type").and_then(Value::as_str) {
            Some("tool") => validate_tool_step(step, i)?,
            Some("final") => {
                for key in TOOL_ONLY_FIELDS {
                    step.shift_remove(key);
                }
            }
            _ => bail!("Planner step {i} has invalid type: {}", py_str_opt(step.get("type"))),
        }
    }

    // Duplicated ids: the LLM sometimes repeats one; the repeated step is
    // renamed (suffix _b, _c, ...) instead of rejecting the plan.
    let tool_ids: Vec<String> = steps.iter().filter(|s| is_tool(s)).map(step_id).collect();
    if tool_ids.iter().collect::<HashSet<_>>().len() != tool_ids.len() {
        let mut seen: HashSet<String> = HashSet::new();
        for step in steps.iter_mut().filter(|s| is_tool(s)) {
            let orig_id = step_id(step);
            if seen.contains(&orig_id) {
                let mut suffix = b'b';
                let mut new_id = format!("{orig_id}_b");
                while seen.contains(&new_id) {
                    suffix += 1;
                    new_id = format!("{orig_id}_{}", suffix as char);
                }
                step["id"] = json!(new_id);
            }
            seen.insert(step_id(step));
        }
    }

    // Implicit dependencies: the LLM sometimes uses "$step:s1.data.items.0.lon"
    // without declaring depends_on: [s1].
    let all_ids: HashSet<String> = steps.iter().filter(|s| is_tool(s)).map(step_id).collect();
    for step in steps.iter_mut().filter(|s| is_tool(s)) {
        let inferred = extract_step_refs_from_args(step.get("args").unwrap_or(&Value::Null));
        let mut deps = depends_on(step);
        let existing: HashSet<String> = deps.iter().map(id_key).collect();
        let new_deps: Vec<Value> = inferred
            .into_iter()
            .filter(|id| all_ids.contains(id) && !existing.contains(id))
            .map(Value::String)
            .collect();
        if !new_deps.is_empty() {
            // Python rebuilds the list from a set: no duplicates.
            let mut unique = HashSet::new();
            deps.retain(|dep| unique.insert(id_key(dep)));
            deps.extend(new_deps);
            step["depends_on"] = Value::Array(deps);
        }
    }

    // Tolerates plans whose steps come in the wrong order with the right depends_on.
    let mut steps = toposort_steps(steps);

    // Dependencies on steps that do not exist are dropped.
    let all_ids: HashSet<String> = steps.iter().filter(|s| is_tool(s)).map(step_id).collect();
    for step in steps.iter_mut().filter(|s| is_tool(s)) {
        let valid: Vec<Value> = depends_on(step).into_iter().filter(|dep| all_ids.contains(&id_key(dep))).collect();
        step["depends_on"] = Value::Array(valid);
    }

    // A forward reference after the sort means a cycle.
    let mut seen: HashSet<String> = HashSet::new();
    for (i, step) in steps.iter().enumerate().filter(|(_, s)| is_tool(s)) {
        for dep in depends_on(step) {
            if !seen.contains(&id_key(&dep)) {
                bail!(
                    "Planner step {i} depends on future step id after toposort: {} (ciclo detectado)",
                    py_str(&dep)
                );
            }
        }
        seen.insert(step_id(step));
    }

    if steps.last().and_then(|s| s.get("type")).and_then(Value::as_str) != Some("final") {
        bail!("Planner must end with a final step");
    }

    plan["steps"] = Value::Array(steps);
    Ok(plan)
}

fn check_layer(layer: Option<&Value>, valid: &HashSet<&str>, what: &str, place: &str) -> Result<()> {
    let Some(layer) = layer.filter(|v| truthy(v)) else { return Ok(()) };
    if !layer.as_str().is_some_and(|name| valid.contains(name)) {
        bail!("Planner proposed unknown {what} at {place}: {}", py_str(layer));
    }
    Ok(())
}

/// Fails if a step names a layer that is not in the catalog.
pub fn validate_plan_gis_references(plan: &Value, gis_layers_catalog: &[Value]) -> Result<()> {
    let valid: HashSet<&str> =
        gis_layers_catalog.iter().filter_map(|layer| layer.get("name").and_then(Value::as_str)).collect();
    let empty = JsonMap::new();

    let steps = plan.get("steps").and_then(Value::as_array);
    for (i, step) in steps.into_iter().flatten().enumerate() {
        if !is_tool(step) {
            continue;
        }
        let name = step.get("name").and_then(Value::as_str).unwrap_or("");
        let args = step.get("args").and_then(Value::as_object).unwrap_or(&empty);
        let place = format!("step {i}");

        if matches!(name, "spatial.query_layer" | "spatial.nearby") {
            check_layer(args.get("layer"), &valid, "GIS layer", &place)?;
        }
        if name == "spatial.intersects" {
            check_layer(args.get("source_layer"), &valid, "source_layer", &place)?;
            check_layer(args.get("target_layer"), &valid, "target_layer", &place)?;
        }
        if name == "spatial.context_pack" {
            let list = |key: &str| args.get(key).and_then(Value::as_array).cloned().unwrap_or_default();
            for (j, item) in list("nearby").iter().enumerate() {
                check_layer(item.get("layer"), &valid, "nearby.layer", &format!("step {i}, item {j}"))?;
            }
            for (j, item) in list("intersections").iter().enumerate() {
                let place = format!("step {i}, item {j}");
                check_layer(item.get("source_layer"), &valid, "intersections.source_layer", &place)?;
                check_layer(item.get("target_layer"), &valid, "intersections.target_layer", &place)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn err(plan: Value) -> String {
        validate_plan(plan).unwrap_err().to_string()
    }

    #[test]
    fn completes_the_defaults_of_a_tool_step() {
        let plan = json!({"steps": [
            {"type": "tool", "name": "spatial.summary"},
            {"id": "x", "type": "tool", "name": "spatial.nearby", "args": {"layer": "a"}, "required": false,
             "success_criteria": {"path": "data.items", "non_empty": true}, "timeout_s": 2.5, "can_replan": 1},
            {"type": "final", "required": true, "on_fail": "abort"},
        ]});
        let plan = validate_plan(plan).unwrap();
        assert_eq!(
            plan["steps"][0].to_string(),
            r#"{"type":"tool","name":"spatial.summary","id":"s1","args":{},"required":true,"depends_on":[],"on_fail":"abort","success_criteria":{},"timeout_s":0,"max_retries":0,"retry_backoff_s":0,"can_replan":false}"#
        );
        assert_eq!(
            plan["steps"][1].to_string(),
            r#"{"id":"x","type":"tool","name":"spatial.nearby","args":{"layer":"a"},"required":false,"success_criteria":{"path":"data.items","non_empty":true},"timeout_s":2.5,"can_replan":true,"depends_on":[],"on_fail":"continue","max_retries":0,"retry_backoff_s":0}"#
        );
        assert_eq!(plan["steps"][2], json!({"type": "final"}));
    }

    #[test]
    fn rejects_malformed_plans() {
        assert_eq!(err(json!({})), "Planner returned invalid or empty steps");
        assert_eq!(err(json!({"steps": "x"})), "Planner returned invalid or empty steps");
        assert_eq!(err(json!({"steps": [1]})), "Planner step 0 is not an object");
        assert_eq!(err(json!({"steps": [{"type": "other"}]})), "Planner step 0 has invalid type: other");
        assert_eq!(err(json!({"steps": [{}]})), "Planner step 0 has invalid type: None");
        assert_eq!(err(json!({"steps": [{"type": "tool"}]})), "Planner tool step 0 missing name");
        let step = |extra: Value| {
            let mut step = json!({"type": "tool", "name": "t"});
            step.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            json!({"steps": [step, {"type": "final"}]})
        };
        assert_eq!(err(step(json!({"args": []}))), "Planner tool step 0 args must be an object");
        assert_eq!(err(step(json!({"depends_on": "s1"}))), "Planner tool step 0 has invalid depends_on");
        assert_eq!(err(step(json!({"on_fail": "retry"}))), "Planner tool step 0 has invalid on_fail");
        assert_eq!(err(step(json!({"hypothesis": 3}))), "Planner tool step 0 has invalid hypothesis");
        assert_eq!(err(step(json!({"timeout_s": -1}))), "Planner tool step 0 has invalid timeout_s");
        assert_eq!(err(step(json!({"max_retries": 1.5}))), "Planner tool step 0 has invalid max_retries");
        assert_eq!(err(step(json!({"retry_backoff_s": "x"}))), "Planner tool step 0 has invalid retry_backoff_s");
        assert_eq!(err(step(json!({"success_criteria": []}))), "Planner success_criteria must be an object");
        assert_eq!(
            err(step(json!({"success_criteria": {"gt": 0}}))),
            "Planner success_criteria requires path when operators are present"
        );
        assert_eq!(
            err(step(json!({"success_criteria": {"path": "data.n", "gt": 0, "lt": 5}}))),
            "Planner success_criteria supports only one operator per step"
        );
        assert_eq!(
            err(json!({"steps": [{"type": "tool", "name": "t"}]})),
            "Planner must end with a final step"
        );
    }

    #[test]
    fn duplicated_ids_are_renamed() {
        let plan = json!({"steps": [
            {"id": "s1", "type": "tool", "name": "a"},
            {"id": "s1", "type": "tool", "name": "b"},
            {"id": "s1", "type": "tool", "name": "c"},
            {"type": "final"},
        ]});
        let plan = validate_plan(plan).unwrap();
        let ids: Vec<&str> = plan["steps"].as_array().unwrap().iter().filter_map(|s| s["id"].as_str()).collect();
        assert_eq!(ids, ["s1", "s1_b", "s1_c"]);
    }

    #[test]
    fn dependencies_are_inferred_sorted_and_cleaned() {
        let plan = json!({"steps": [
            {"id": "s2", "type": "tool", "name": "spatial.nearby", "depends_on": ["ghost"],
             "args": {"point": {"lon": "$step:s1.data.items.0.lon", "lat": "$step:s1.data.items.0.lat"}}},
            {"id": "s1", "type": "tool", "name": "spatial.query_layer", "args": {}},
            {"type": "final"},
        ]});
        let plan = validate_plan(plan).unwrap();
        let steps = plan["steps"].as_array().unwrap();
        assert_eq!(steps[0]["id"], "s1");
        assert_eq!(steps[1]["id"], "s2");
        assert_eq!(steps[1]["depends_on"], json!(["s1"]));
        assert_eq!(steps[2], json!({"type": "final"}));
    }

    #[test]
    fn a_cycle_is_an_error() {
        let plan = json!({"steps": [
            {"id": "s1", "type": "tool", "name": "a", "depends_on": ["s2"]},
            {"id": "s2", "type": "tool", "name": "b", "depends_on": ["s1"]},
            {"type": "final"},
        ]});
        assert_eq!(
            err(plan),
            "Planner step 0 depends on future step id after toposort: s2 (ciclo detectado)"
        );
    }

    #[test]
    fn unknown_layers_are_rejected() {
        let catalog = vec![json!({"name": "tramos"}), json!({"name": "zonas"})];
        let plan = |name: &str, args: Value| json!({"steps": [{"type": "tool", "name": name, "args": args}]});
        assert!(validate_plan_gis_references(&plan("spatial.query_layer", json!({"layer": "tramos"})), &catalog).is_ok());
        assert!(validate_plan_gis_references(&plan("spatial.measure", json!({"layer": "nope"})), &catalog).is_ok());
        let error = |name: &str, args: Value| {
            validate_plan_gis_references(&plan(name, args), &catalog).unwrap_err().to_string()
        };
        assert_eq!(
            error("spatial.nearby", json!({"layer": "nope"})),
            "Planner proposed unknown GIS layer at step 0: nope"
        );
        assert_eq!(
            error("spatial.intersects", json!({"source_layer": "tramos", "target_layer": "x"})),
            "Planner proposed unknown target_layer at step 0: x"
        );
        assert_eq!(
            error("spatial.context_pack", json!({"intersections": [{"source_layer": "y", "target_layer": "zonas"}]})),
            "Planner proposed unknown intersections.source_layer at step 0, item 0: y"
        );
    }
}
