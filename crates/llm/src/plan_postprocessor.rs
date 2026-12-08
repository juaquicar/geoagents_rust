//! Postprocessing of the plan of the LLM.
//!
//! The planner decides the plan. Here it is only left executable:
//!
//!   * args that come from the context are completed (bbox and zoom of the
//!     map, points of a trace) and so is the layer the plan left unnamed
//!   * limits, radii and tolerances are bounded
//!   * repeated steps and steps over layers that do not exist are removed
//!     (they are not replaced with another layer)
//!
//! And there is a safety net: if the plan brings no step that can run, one
//! is built from the keywords of the goal. The keywords never add, remove or
//! replace steps of a usable plan.

use std::collections::HashSet;

use geoagents_common::inference::{
    infer_intersection_layers, infer_nearby_layer, infer_network_layer, infer_query_layer,
};
use geoagents_common::util::{num, truthy};
use geoagents_common::JsonMap;
use serde_json::{json, Value};

use crate::pyfmt::{py_float, py_int, py_max, py_min, py_repr};

const LAYER_ARG_TOOLS: [&str; 5] = [
    "spatial.query_layer",
    "spatial.nearby",
    "spatial.network_trace",
    "spatial.route_cost",
    "spatial.network_service_area",
];

const SERVICE_AREA_PATHS: [&str; 4] = [
    "data.reachable",
    "data.reachable_segment_count",
    "data.reachable_node_count",
    "data.total_reachable_length_m",
];

/// Default hypothesis and success criteria of the network tools.
fn network_defaults(tool: &str) -> Option<(&'static str, Value)> {
    match tool {
        "spatial.network_trace" => {
            Some(("A network route joins the two points", json!({"path": "data.path_found", "equals": true})))
        }
        "spatial.route_cost" => Some((
            "A network route with a cost can be computed between the two points",
            json!({"path": "data.total_cost", "gt": 0}),
        )),
        "spatial.network_service_area" => {
            Some(("The network is reachable from the origin", json!({"path": "data.reachable", "equals": true})))
        }
        _ => None,
    }
}

fn opt_layer(layer: Option<String>) -> Value {
    layer.map(Value::String).unwrap_or(Value::Null)
}

fn is_truthy(map: &JsonMap, key: &str) -> bool {
    map.get(key).is_some_and(truthy)
}

/// Leaves the plan executable. `payload` is the input of the run (`goal`,
/// `map_context`, `trace_context`).
pub fn normalize_plan(plan: &Value, payload: &Value, agent_profile: &str, gis_layers_catalog: &[Value]) -> Value {
    let empty = json!({});
    let goal = payload.get("goal").and_then(Value::as_str).unwrap_or("").to_lowercase();
    let map_context = payload.get("map_context").filter(|v| v.is_object()).unwrap_or(&empty);
    let trace_context = payload.get("trace_context").filter(|v| v.is_object()).unwrap_or(&empty);
    let valid_names: HashSet<&str> =
        gis_layers_catalog.iter().filter_map(|layer| layer.get("name").and_then(Value::as_str)).collect();
    let is_valid = |layer: Option<&Value>| layer.and_then(Value::as_str).is_some_and(|name| valid_names.contains(name));
    let bbox = map_context.get("bbox").filter(|v| truthy(v));

    let mut plan = plan.clone();
    let mut steps: Vec<Value> = Vec::new();
    let mut seen: HashSet<(String, String)> = HashSet::new();

    let plan_steps = plan.get("steps").and_then(Value::as_array).cloned().unwrap_or_default();
    for mut step in plan_steps {
        let step_type = step.get("type").and_then(Value::as_str);
        if step_type == Some("final") {
            continue;
        }
        if step_type != Some("tool") {
            steps.push(step);
            continue;
        }

        let name = step.get("name").and_then(Value::as_str).unwrap_or("").to_string();
        let args = step.get("args").and_then(Value::as_object).cloned().unwrap_or_default();
        let args = inject_map_context(&name, args, map_context, trace_context);
        let args = inject_gis_inference(&name, args, &goal, gis_layers_catalog);
        let args = normalize_tool_args(&name, args);

        // A step over a layer that does not exist (not even after the inference) cannot run.
        if name == "spatial.intersects" && !(is_valid(args.get("source_layer")) && is_valid(args.get("target_layer")))
        {
            continue;
        }
        if LAYER_ARG_TOOLS.contains(&name.as_str())
            && args.get("layer").is_some_and(|layer| !layer.is_null())
            && !is_valid(args.get("layer"))
        {
            continue;
        }

        step["args"] = Value::Object(args);
        complete_network_step(&mut step, bbox);

        let signature = tool_signature(&name, &step["args"]);
        if !seen.insert(signature) {
            continue;
        }
        steps.push(step);
    }

    let is_tool = |step: &Value| step.get("type").and_then(Value::as_str) == Some("tool");
    if !steps.iter().any(|step| is_tool(step) && step_is_usable(step)) {
        let profile = if agent_profile.is_empty() { "compact" } else { agent_profile };
        if let Some(fallback) = fallback_step(&goal, map_context, trace_context, profile, gis_layers_catalog) {
            // The tool steps there were could not run: they are replaced.
            steps.retain(|step| !is_tool(step));
            steps.push(fallback);
        }
    }

    plan["steps"] = Value::Array(remove_redundant_steps(steps));
    plan
}

/// Two steps with the same tool and the same arguments are the same step.
fn tool_signature(name: &str, args: &Value) -> (String, String) {
    let text = match args.as_object() {
        Some(map) => {
            let mut items: Vec<(&String, &Value)> = map.iter().collect();
            items.sort_by(|a, b| a.0.cmp(b.0));
            items.iter().map(|(key, value)| format!("({key:?}, {})", py_repr(value))).collect::<Vec<_>>().join(", ")
        }
        None => py_repr(args),
    };
    (name.to_string(), text)
}

fn inject_map_context(tool_name: &str, mut args: JsonMap, map_context: &Value, trace_context: &Value) -> JsonMap {
    let bbox = map_context.get("bbox").filter(|v| truthy(v));
    let zoom = map_context.get("zoom").filter(|v| !v.is_null());

    if matches!(
        tool_name,
        "spatial.summary"
            | "spatial.context_pack"
            | "spatial.intersects"
            | "spatial.network_trace"
            | "spatial.route_cost"
            | "spatial.network_service_area"
    ) {
        if let (false, Some(bbox)) = (args.contains_key("bbox"), bbox) {
            args.insert("bbox".into(), bbox.clone());
        }
    }

    if tool_name == "spatial.query_layer" {
        // A plan with attribute filters and no bbox left it out on purpose
        // (typically a lookup by id, which must not be bounded by the view).
        let has_filters = is_truthy(&args, "filters");
        if let (false, Some(bbox), false) = (args.contains_key("bbox"), bbox, has_filters) {
            args.insert("bbox".into(), bbox.clone());
        }
    }

    if matches!(tool_name, "spatial.summary" | "spatial.context_pack") {
        if let (false, Some(zoom)) = (args.contains_key("zoom"), zoom) {
            args.insert("zoom".into(), zoom.clone());
        }
    }

    if matches!(tool_name, "spatial.network_trace" | "spatial.route_cost") {
        for key in ["start_point", "end_point"] {
            if let (false, Some(point)) = (args.contains_key(key), trace_context.get(key).filter(|v| truthy(v))) {
                args.insert(key.into(), point.clone());
            }
        }
    }
    args
}

/// Sets the layer the plan left unnamed. A named layer that does not exist is
/// not replaced with another one: that step is dropped, because answering
/// over a guessed layer gives a wrong result that looks right.
fn inject_gis_inference(tool_name: &str, mut args: JsonMap, goal: &str, catalog: &[Value]) -> JsonMap {
    if tool_name == "spatial.intersects" {
        if !is_truthy(&args, "source_layer") || !is_truthy(&args, "target_layer") {
            let (source, target) = infer_intersection_layers(goal, catalog);
            for (key, inferred) in [("source_layer", source), ("target_layer", target)] {
                if !is_truthy(&args, key) {
                    args.insert(key.into(), opt_layer(inferred));
                }
            }
        }
    } else if !is_truthy(&args, "layer") {
        let inferred = match tool_name {
            "spatial.nearby" => Some(infer_nearby_layer(goal, catalog)),
            "spatial.query_layer" => Some(infer_query_layer(goal, catalog)),
            "spatial.network_trace" | "spatial.route_cost" | "spatial.network_service_area" => {
                Some(infer_network_layer(goal, catalog))
            }
            _ => None,
        };
        if let Some(layer) = inferred {
            args.insert("layer".into(), opt_layer(layer));
        }
    }
    args
}

/// `max(low, min(int(value), high))`, or the default when it is not an integer.
fn clamp_int(value: &Value, low: i64, high: i64, default: i64) -> Value {
    json!(py_int(value).map(|v| v.min(high).max(low)).unwrap_or(default))
}

/// `max(low, min(float(value), high))`, or the default when it is not a number.
fn clamp_float(value: &Value, low: f64, high: f64, default: f64) -> Value {
    num(py_float(value).map(|v| py_max(low, py_min(v, high))).unwrap_or(default))
}

fn clamp_arg(args: &mut JsonMap, key: &str, clamp: impl Fn(&Value) -> Value) -> bool {
    match args.get(key).map(clamp) {
        Some(value) => {
            args.insert(key.into(), value);
            true
        }
        None => false,
    }
}

fn bool_arg(args: &mut JsonMap, key: &str) -> bool {
    clamp_arg(args, key, |value| json!(truthy(value)))
}

fn normalize_tool_args(tool_name: &str, mut args: JsonMap) -> JsonMap {
    if matches!(tool_name, "spatial.summary" | "spatial.context_pack") {
        clamp_arg(&mut args, "per_layer_limit", |v| clamp_int(v, 1, 50, 10));
        clamp_arg(&mut args, "simplify_meters", |v| clamp_float(v, 0.0, 50.0, 0.0));
        if args.get("layers").and_then(Value::as_array).is_some_and(Vec::is_empty) {
            args.shift_remove("layers");
        }
        bool_arg(&mut args, "random_sample");
        bool_arg(&mut args, "include_geom");
    }

    if matches!(tool_name, "spatial.query_layer" | "spatial.nearby" | "spatial.intersects") {
        if !clamp_arg(&mut args, "limit", |v| clamp_int(v, 1, 200, 50)) {
            args.insert("limit".into(), json!(50));
        }
        if !clamp_arg(&mut args, "offset", |v| json!(py_int(v).map(|o| o.max(0)).unwrap_or(0))) {
            args.insert("offset".into(), json!(0));
        }
        clamp_arg(&mut args, "simplify_meters", |v| clamp_float(v, 0.0, 50.0, 0.0));
        bool_arg(&mut args, "include_geom");
    }

    if tool_name == "spatial.nearby" && !clamp_arg(&mut args, "radius_m", |v| clamp_float(v, 1.0, 50000.0, 250.0)) {
        args.insert("radius_m".into(), json!(250.0));
    }

    if matches!(tool_name, "spatial.network_trace" | "spatial.route_cost") {
        if !bool_arg(&mut args, "include_geom") {
            args.insert("include_geom".into(), json!(true));
        }
        if !clamp_arg(&mut args, "max_snap_distance_m", |v| clamp_float(v, 1.0, 5000.0, 250.0)) {
            args.insert("max_snap_distance_m".into(), json!(250.0));
        }
    }
    args
}

fn is_valid_lonlat_point(point: Option<&Value>) -> bool {
    let present = |key: &str| point.and_then(|p| p.get(key)).is_some_and(|v| !v.is_null());
    point.is_some_and(Value::is_object) && present("lon") && present("lat")
}

fn has_route_args(args: &JsonMap) -> bool {
    is_truthy(args, "layer")
        && is_valid_lonlat_point(args.get("start_point"))
        && is_valid_lonlat_point(args.get("end_point"))
}

/// A tool step with the args its tool needs to run. A tool that is not listed
/// here counts as usable: it checks its own args.
fn step_is_usable(step: &Value) -> bool {
    let empty = JsonMap::new();
    let args = step.get("args").and_then(Value::as_object).unwrap_or(&empty);
    match step.get("name").and_then(Value::as_str).unwrap_or("") {
        "spatial.intersects" => is_truthy(args, "source_layer") && is_truthy(args, "target_layer"),
        "spatial.nearby" => is_truthy(args, "layer") && is_truthy(args, "point"),
        "spatial.query_layer" => is_truthy(args, "layer"),
        "spatial.network_trace" | "spatial.route_cost" => has_route_args(args),
        "spatial.network_service_area" => {
            is_truthy(args, "layer") && is_valid_lonlat_point(args.get("origin_point"))
        }
        _ => true,
    }
}

fn set_default(args: &mut JsonMap, key: &str, value: Value) {
    if !args.contains_key(key) {
        args.insert(key.into(), value);
    }
}

/// Leaves executable a network step the plan already brings: without points,
/// the route goes from corner to corner of the view and the service area
/// starts at its centre.
fn complete_network_step(step: &mut Value, bbox: Option<&Value>) {
    let name = step.get("name").and_then(Value::as_str).unwrap_or("").to_string();
    let Some((hypothesis, criteria)) = network_defaults(&name) else { return };

    if let Some(args) = step.get_mut("args").and_then(Value::as_object_mut) {
        if name == "spatial.network_service_area" {
            if let (false, Some(bbox)) = (is_valid_lonlat_point(args.get("origin_point")), bbox) {
                args.insert("origin_point".into(), bbox_center(Some(bbox)));
            }
            set_default(args, "include_geom", json!(true));
            set_default(args, "max_snap_distance_m", json!(250.0));
        } else if let Some(bbox) = bbox {
            if !is_truthy(args, "start_point") {
                args.insert("start_point".into(), bbox_corner_start(Some(bbox)));
            }
            if !is_truthy(args, "end_point") {
                args.insert("end_point".into(), bbox_corner_end(Some(bbox)));
            }
        }
        if name != "spatial.network_trace" {
            set_default(args, "metric", json!("cost"));
        }
    }

    let Some(step) = step.as_object_mut() else { return };
    if step.get("hypothesis").and_then(Value::as_str).unwrap_or("").trim().is_empty() {
        step.insert("hypothesis".into(), json!(hypothesis));
    }
    // The LLM tends to make up paths like "data.area" for the service area.
    let existing = step.get("success_criteria").filter(|v| truthy(v));
    let made_up = name == "spatial.network_service_area"
        && !existing
            .and_then(|c| c.get("path"))
            .and_then(Value::as_str)
            .is_some_and(|path| SERVICE_AREA_PATHS.contains(&path));
    if existing.is_none() || made_up {
        step.insert("success_criteria".into(), criteria);
    }
}

/// Default step for a plan with nothing executable, from the keywords of the
/// goal. None if the goal does not say enough or context is missing.
fn fallback_step(
    goal: &str,
    map_context: &Value,
    trace_context: &Value,
    profile: &str,
    catalog: &[Value],
) -> Option<Value> {
    let bbox = map_context.get("bbox").filter(|v| truthy(v));

    let step = |tool: &str, args: Value| -> Value {
        let args = normalize_tool_args(tool, args.as_object().cloned().unwrap_or_default());
        let mut new = json!({"id": "s1", "type": "tool", "name": tool, "args": args, "required": true});
        if let Some((hypothesis, criteria)) = network_defaults(tool) {
            new["hypothesis"] = json!(hypothesis);
            new["success_criteria"] = criteria;
            new["can_replan"] = json!(true);
        }
        new
    };
    let with_bbox = |mut args: Value| -> Value {
        if let Some(bbox) = bbox {
            args["bbox"] = bbox.clone();
        }
        args
    };

    if goal_is_intersection(goal) {
        let (source, target) = infer_intersection_layers(goal, catalog);
        let (source, target) = (source.filter(|s| !s.is_empty())?, target.filter(|t| !t.is_empty())?);
        return Some(step(
            "spatial.intersects",
            with_bbox(json!({"source_layer": source, "target_layer": target, "limit": 20})),
        ));
    }

    let is_route_cost = goal_is_route_cost(goal);
    if is_route_cost || goal_is_network_trace(goal) {
        let layer = infer_network_layer(goal, catalog).filter(|l| !l.is_empty())?;
        let point = |key: &str, corner: fn(Option<&Value>) -> Value| {
            trace_context.get(key).filter(|v| truthy(v)).cloned().or_else(|| bbox.map(|b| corner(Some(b))))
        };
        let start = point("start_point", bbox_corner_start)?;
        let end = point("end_point", bbox_corner_end)?;
        let mut args = json!({"layer": layer, "start_point": start, "end_point": end});
        if is_route_cost {
            args["metric"] = json!("cost");
        }
        let tool = if is_route_cost { "spatial.route_cost" } else { "spatial.network_trace" };
        return Some(step(tool, with_bbox(args)));
    }

    if goal_is_network_service_area(goal) {
        let layer = infer_network_layer(goal, catalog).filter(|l| !l.is_empty())?;
        let bbox = bbox?;
        return Some(step(
            "spatial.network_service_area",
            json!({
                "layer": layer, "origin_point": bbox_center(Some(bbox)), "metric": "cost",
                "include_geom": true, "max_snap_distance_m": 250.0, "bbox": bbox,
            }),
        ));
    }

    if goal_is_nearby(goal) {
        let layer = infer_nearby_layer(goal, catalog).filter(|l| !l.is_empty())?;
        let bbox = bbox?;
        return Some(step(
            "spatial.nearby",
            json!({"layer": layer, "point": bbox_center(Some(bbox)), "radius_m": 250, "limit": 10}),
        ));
    }

    if goal_is_layer_exploration(goal) {
        let layer = infer_query_layer(goal, catalog).filter(|l| !l.is_empty())?;
        return Some(step("spatial.query_layer", with_bbox(json!({"layer": layer, "limit": 50}))));
    }

    if goal_is_general_summary(goal) {
        let bbox = bbox?;
        return Some(step(
            "spatial.context_pack",
            json!({
                "bbox": bbox,
                "zoom": map_context.get("zoom").cloned().unwrap_or(Value::Null),
                "profile": if profile == "compact" { "compact" } else { "rich" },
            }),
        ));
    }
    None
}

/// context_pack already brings the counts of summary. Leaves a single `final` at the end.
fn remove_redundant_steps(steps: Vec<Value>) -> Vec<Value> {
    let kind = |step: &Value, expected: &str| step.get("type").and_then(Value::as_str) == Some(expected);
    let named = |step: &Value, name: &str| kind(step, "tool") && step.get("name").and_then(Value::as_str) == Some(name);
    let has_context_pack = steps.iter().any(|step| named(step, "spatial.context_pack"));
    let mut out: Vec<Value> = steps
        .into_iter()
        .filter(|step| !kind(step, "final") && !(has_context_pack && named(step, "spatial.summary")))
        .collect();
    out.push(json!({"type": "final"}));
    out
}

fn contains_any(goal: &str, keywords: &[&str]) -> bool {
    keywords.iter().any(|keyword| goal.contains(keyword))
}

fn goal_is_general_summary(goal: &str) -> bool {
    contains_any(
        goal,
        &[
            "resume", "resumen", "analiza", "analizar", "qué hay", "que hay", "qué existe", "contexto espacial",
            "trozo de mapa", "elementos detectados", "hazme un resumen", "resumir",
        ],
    )
}

fn goal_is_nearby(goal: &str) -> bool {
    contains_any(goal, &["cerca", "cercano", "proximidad", "alrededor", "nearby", "near"])
}

fn goal_is_intersection(goal: &str) -> bool {
    contains_any(
        goal,
        &[
            "intersección", "interseccion", "intersecta", "intersectan", "dentro de", "caen dentro",
            "están dentro", "estan dentro", "solapan", "solape", "cruzan", "cross", "within", "contains",
        ],
    )
}

fn goal_is_layer_exploration(goal: &str) -> bool {
    contains_any(goal, &["explora la capa", "explorar la capa", "consulta la capa", "query layer", "ver la capa"])
}

fn goal_is_network_trace(goal: &str) -> bool {
    contains_any(
        goal,
        &["traza", "trace", "conecta", "conectar", "conectividad", "segmentos que conectan", "tramos que conectan"],
    )
}

fn goal_is_network_service_area(goal: &str) -> bool {
    contains_any(
        goal,
        &[
            "area de servicio", "área de servicio", "cobertura de red", "área alcanzable", "area alcanzable",
            "alcanzable desde", "network_service_area", "service area", "servicearea",
        ],
    )
}

fn goal_is_route_cost(goal: &str) -> bool {
    let has_route = contains_any(goal, &["ruta", "route", "camino", "path", "trazado"]);
    let has_cost =
        contains_any(goal, &["coste", "costo", "cost", "métrica", "metrica", "penalización", "penalizacion"]);
    has_route && has_cost
}

fn bbox_side(bbox: &Value, key: &str) -> f64 {
    bbox.get(key).and_then(py_float).unwrap_or(0.0)
}

fn lonlat(lon: f64, lat: f64) -> Value {
    json!({"lon": num(lon), "lat": num(lat)})
}

fn bbox_center(bbox: Option<&Value>) -> Value {
    match bbox {
        Some(bbox) => lonlat(
            (bbox_side(bbox, "west") + bbox_side(bbox, "east")) / 2.0,
            (bbox_side(bbox, "south") + bbox_side(bbox, "north")) / 2.0,
        ),
        None => lonlat(0.0, 0.0),
    }
}

fn bbox_corner_start(bbox: Option<&Value>) -> Value {
    match bbox {
        Some(bbox) => lonlat(bbox_side(bbox, "west"), bbox_side(bbox, "south")),
        None => lonlat(0.0, 0.0),
    }
}

fn bbox_corner_end(bbox: Option<&Value>) -> Value {
    match bbox {
        Some(bbox) => lonlat(bbox_side(bbox, "east"), bbox_side(bbox, "north")),
        None => lonlat(0.0, 0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_args_are_bounded_like_python() {
        let args = |tool: &str, args: Value| Value::Object(normalize_tool_args(tool, args.as_object().unwrap().clone()));
        assert_eq!(
            args("spatial.query_layer", json!({"layer": "a", "limit": 5000, "offset": -3, "simplify_meters": "80"}))
                .to_string(),
            r#"{"layer":"a","limit":200,"offset":0,"simplify_meters":50.0}"#
        );
        assert_eq!(
            args("spatial.nearby", json!({"layer": "a", "limit": "x", "radius_m": 60, "include_geom": 0})).to_string(),
            r#"{"layer":"a","limit":50,"radius_m":60.0,"include_geom":false,"offset":0}"#
        );
        assert_eq!(
            args("spatial.nearby", json!({})).to_string(),
            r#"{"limit":50,"offset":0,"radius_m":250.0}"#
        );
        assert_eq!(
            args("spatial.context_pack", json!({"per_layer_limit": 0, "layers": [], "random_sample": "yes"}))
                .to_string(),
            r#"{"per_layer_limit":1,"random_sample":true}"#
        );
        assert_eq!(
            args("spatial.route_cost", json!({"max_snap_distance_m": 99999})).to_string(),
            r#"{"max_snap_distance_m":5000.0,"include_geom":true}"#
        );
        assert_eq!(args("spatial.aggregate", json!({"limit": 5000})), json!({"limit": 5000}));
    }

    #[test]
    fn repeated_steps_have_the_same_signature() {
        let a = tool_signature("t", &json!({"layer": "x", "group_by": ["tipo"]}));
        let b = tool_signature("t", &json!({"group_by": ["tipo"], "layer": "x"}));
        assert_eq!(a, b);
        assert_ne!(a, tool_signature("t", &json!({"layer": "x", "group_by": ["estado"]})));
    }
}
