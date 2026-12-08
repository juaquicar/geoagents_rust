//! Classification of a goal and of what a run did.

use serde_json::Value;

use super::catalog::{KEYWORD_ANALYSIS_TYPES, TOOL_ANALYSIS_TYPES};
use super::text::normalize_goal;
use geoagents_common::util::truthy;

/// Appends the values that are not there yet (and are not empty).
pub fn add_unique<I, S>(values: &mut Vec<String>, new_values: I)
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    for value in new_values {
        let value = value.as_ref();
        if !value.is_empty() && !values.iter().any(|v| v == value) {
            values.push(value.to_string());
        }
    }
}

/// Domain of a goal, from the tools used and from its words. First match wins.
pub fn classify_goal_domain<S: AsRef<str>>(goal: &str, tools_used: &[S]) -> &'static str {
    let normalized = normalize_goal(goal);
    let used = |tools: &[&str]| tools.iter().any(|tool| tools_used.iter().any(|t| t.as_ref() == *tool));
    let says = |tokens: &[&str]| tokens.iter().any(|token| normalized.contains(token));

    // Network / topology
    if used(&["spatial.network_trace", "spatial.route_cost", "spatial.network_service_area"])
        || says(&["traza", "trace", "network", "grafo", "topolog", "ruta de red", "conectividad", " red"])
    {
        return "network";
    }
    // Spatial relations between layers
    if used(&["spatial.intersects", "spatial.overlay", "spatial.spatial_join"])
        || says(&["interse", "solap", "cruce", "contiene", "superpone", "overlay", "join"])
    {
        return "spatial_relation";
    }
    // Density / clustering
    if used(&["spatial.cluster_dbscan", "spatial.grid_stats"])
        || says(&["cluster", "hotspot", "densidad", "mapa de calor", "concentra"])
    {
        return "density_clustering";
    }
    // Proximity / distance
    if used(&["spatial.nearby", "spatial.within_distance", "spatial.nearest_neighbor", "spatial.buffer"])
        || says(&["cerca", "proxim", "nearby", "mas cercano", "mas cercana", "radio", "buffer"])
    {
        return "proximity";
    }
    // Measurement / geometry
    if used(&[
        "spatial.measure",
        "spatial.convex_hull",
        "spatial.centroid",
        "spatial.dissolve",
        "spatial.voronoi",
        "spatial.difference",
    ]) || says(&["longitud", "area total", "superficie", "centroide", "envolvente", "voronoi"])
    {
        return "geometry_analysis";
    }
    // Statistics / aggregation
    if used(&["spatial.aggregate", "spatial.count_within"])
        || says(&["por tipo", "por categoria", "cuantos hay", "estadistic", "agrup"])
    {
        return "statistical_analysis";
    }
    // Quality / topology
    if used(&["spatial.topology_check"]) || says(&["topolog", "invalida", "integridad", "validez", "errores geomet"])
    {
        return "quality_check";
    }
    // Context / overview
    if used(&["spatial.context_pack"]) || says(&["contexto", "entorno", "overview", "resumen general"]) {
        return "spatial_context";
    }
    // Inspection / query
    if used(&["spatial.query_layer"]) || says(&["inventario", "listar", "que campos", "registros de"]) {
        return "layer_inspection";
    }
    "generic_spatial"
}

/// Analysis types of a run: by the tools used, the words of the goal and the plan.
pub fn infer_analysis_types<S: AsRef<str>>(goal: &str, plan: Option<&Value>, tools_used: &[S]) -> Vec<String> {
    let mut analysis_types: Vec<String> = Vec::new();

    for tool_name in tools_used {
        if let Some((_, analysis)) = TOOL_ANALYSIS_TYPES.iter().find(|(tool, _)| *tool == tool_name.as_ref()) {
            add_unique(&mut analysis_types, [analysis]);
        }
    }

    let normalized_goal = normalize_goal(goal);
    for (token, analysis_type) in KEYWORD_ANALYSIS_TYPES {
        if normalized_goal.contains(token) {
            add_unique(&mut analysis_types, [analysis_type]);
        }
    }

    let steps = plan.and_then(|p| p.get("steps")).and_then(Value::as_array);
    for step in steps.into_iter().flatten() {
        if step.get("type").and_then(Value::as_str) != Some("tool") {
            continue;
        }
        if step.get("success_criteria").is_some_and(truthy) {
            add_unique(&mut analysis_types, ["verification_driven"]);
        }
        if step.get("can_replan").is_some_and(truthy) {
            add_unique(&mut analysis_types, ["replanning"]);
        }
    }

    if analysis_types.is_empty() {
        analysis_types.push("generic_spatial".to_string());
    }
    analysis_types
}

const LAYER_KEYS: [&str; 3] = ["layer", "source_layer", "target_layer"];

fn collect_layers(value: &Value, layers: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            for (key, item) in map {
                match item.as_str() {
                    Some(text) if LAYER_KEYS.contains(&key.as_str()) && !text.trim().is_empty() => {
                        add_unique(layers, [text.trim()]);
                    }
                    _ => collect_layers(item, layers),
                }
            }
        }
        Value::Array(items) => items.iter().for_each(|item| collect_layers(item, layers)),
        _ => {}
    }
}

/// Layers named in the plan and in the arguments and results of the executed steps.
pub fn infer_layers(plan: Option<&Value>, executed_outputs: &[Value]) -> Vec<String> {
    let mut layers = Vec::new();
    if let Some(plan) = plan {
        collect_layers(plan, &mut layers);
    }
    for output in executed_outputs {
        for key in ["resolved_args", "data"] {
            if let Some(value) = output.get(key) {
                collect_layers(value, &mut layers);
            }
        }
    }
    layers
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const NO_TOOLS: &[&str] = &[];

    #[test]
    fn classifies_the_domain() {
        assert_eq!(classify_goal_domain("Traza una ruta de red", NO_TOOLS), "network");
        assert_eq!(classify_goal_domain("Analiza la red de distribución", NO_TOOLS), "network");
        assert_eq!(classify_goal_domain("Network analysis", NO_TOOLS), "network");
        assert_eq!(classify_goal_domain("Recorre el grafo topológico", NO_TOOLS), "network");
        assert_eq!(classify_goal_domain("¿Qué tramos intersectan con parcelas?", NO_TOOLS), "spatial_relation");
        assert_eq!(classify_goal_domain("Busca puntos cercanos", NO_TOOLS), "proximity");
        assert_eq!(classify_goal_domain("hola", &["spatial.aggregate"]), "statistical_analysis");
        assert_eq!(classify_goal_domain("hola", NO_TOOLS), "generic_spatial");
    }

    #[test]
    fn infers_analysis_types_from_goal_and_plan() {
        let plan = json!({"steps": [{
            "type": "tool", "name": "spatial.network_trace",
            "success_criteria": {"path": "data.path_found", "equals": true}, "can_replan": true,
        }]});
        let result = infer_analysis_types("Traza una ruta", Some(&plan), &["spatial.network_trace"]);
        assert_eq!(result, vec!["network_trace", "verification_driven", "replanning"]);
        assert_eq!(infer_analysis_types("hola", None, NO_TOOLS), vec!["generic_spatial"]);
    }

    #[test]
    fn infers_layers_from_plan_and_outputs() {
        let plan = json!({"steps": [{"type": "tool", "args": {"layer": "demo_lines"}}]});
        let outputs =
            vec![json!({"resolved_args": {"source_layer": "demo_points"}, "data": {"target_layer": "demo_polygons"}})];
        assert_eq!(infer_layers(Some(&plan), &outputs), vec!["demo_lines", "demo_points", "demo_polygons"]);
    }
}
