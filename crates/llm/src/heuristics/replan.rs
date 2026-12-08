//! Alternatives to try when a tool fails.

use super::selection::select_initial_tools;

/// Failed tool → alternatives, in order of preference.
pub const FALLBACK_MAP: &[(&str, &[&str])] = &[
    // Network: after a failed trace, the costed route and then a query
    ("spatial.network_trace", &["spatial.route_cost", "spatial.query_layer", "spatial.context_pack"]),
    ("spatial.route_cost", &["spatial.network_trace", "spatial.query_layer", "spatial.context_pack"]),
    ("spatial.network_service_area", &["spatial.nearby", "spatial.within_distance", "spatial.query_layer"]),
    // Spatial relations
    ("spatial.intersects", &["spatial.within_distance", "spatial.nearby", "spatial.query_layer"]),
    ("spatial.overlay", &["spatial.intersects", "spatial.spatial_join", "spatial.query_layer"]),
    ("spatial.spatial_join", &["spatial.intersects", "spatial.nearby", "spatial.query_layer"]),
    ("spatial.within_distance", &["spatial.nearby", "spatial.intersects", "spatial.query_layer"]),
    ("spatial.nearest_neighbor", &["spatial.nearby", "spatial.within_distance", "spatial.query_layer"]),
    // Proximity
    ("spatial.nearby", &["spatial.within_distance", "spatial.context_pack", "spatial.query_layer"]),
    ("spatial.buffer", &["spatial.nearby", "spatial.within_distance", "spatial.query_layer"]),
    // Density / clustering
    ("spatial.cluster_dbscan", &["spatial.grid_stats", "spatial.aggregate", "spatial.query_layer"]),
    ("spatial.grid_stats", &["spatial.cluster_dbscan", "spatial.aggregate", "spatial.query_layer"]),
    // Statistics
    ("spatial.aggregate", &["spatial.count_within", "spatial.query_layer"]),
    ("spatial.count_within", &["spatial.aggregate", "spatial.query_layer"]),
    // Geometry
    ("spatial.dissolve", &["spatial.overlay", "spatial.aggregate", "spatial.query_layer"]),
    ("spatial.centroid", &["spatial.query_layer"]),
    ("spatial.convex_hull", &["spatial.measure", "spatial.query_layer"]),
    ("spatial.voronoi", &["spatial.buffer", "spatial.nearby", "spatial.query_layer"]),
    ("spatial.measure", &["spatial.query_layer", "spatial.summary"]),
    ("spatial.difference", &["spatial.overlay", "spatial.query_layer"]),
    // Quality
    ("spatial.topology_check", &["spatial.query_layer", "spatial.summary"]),
    // Query / summary
    ("spatial.query_layer", &["spatial.summary", "spatial.context_pack"]),
    ("spatial.summary", &["spatial.query_layer", "spatial.context_pack"]),
    ("spatial.context_pack", &["spatial.query_layer", "spatial.nearby"]),
];

/// Up to three tools to try after `failed_tool`: its alternatives, then the
/// ones the goal suggests. A non-empty `allowlist` filters them.
pub fn select_fallback_tools<S: AsRef<str>>(goal: &str, failed_tool: Option<&str>, allowlist: &[S]) -> Vec<String> {
    let mut suggestions: Vec<String> = FALLBACK_MAP
        .iter()
        .find(|(tool, _)| Some(*tool) == failed_tool)
        .map(|(_, alternatives)| alternatives.iter().map(|tool| tool.to_string()).collect())
        .unwrap_or_default();
    suggestions.extend(select_initial_tools::<&str>(goal, &[]));

    let mut deduped: Vec<String> = Vec::new();
    for tool in suggestions {
        if !tool.is_empty() && !deduped.contains(&tool) {
            deduped.push(tool);
        }
    }
    if !allowlist.is_empty() {
        deduped.retain(|tool| allowlist.iter().any(|allowed| allowed.as_ref() == tool));
    }
    deduped.truncate(3);
    deduped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_for_a_failed_trace() {
        let tools = select_fallback_tools::<&str>("Traza una ruta de red", Some("spatial.network_trace"), &[]);
        assert_eq!(tools, vec!["spatial.route_cost", "spatial.query_layer", "spatial.context_pack"]);
        let tools = select_fallback_tools("Traza una ruta de red", None, &["spatial.query_layer"]);
        assert!(tools.is_empty());
        let tools = select_fallback_tools("hola", Some("spatial.centroid"), &["spatial.query_layer"]);
        assert_eq!(tools, vec!["spatial.query_layer"]);
    }
}
