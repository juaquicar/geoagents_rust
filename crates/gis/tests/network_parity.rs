//! The route engine against reference results of `networkx` (the library the
//! Python GeoAgents uses): same nodes, same edge order, same route among
//! those of equal cost and same order of the reachable nodes.
//!
//! `fixtures/networkx_cases.json` holds random networks with few distinct
//! segment lengths (so many routes tie), repeated endpoints and self-loops,
//! with what networkx answers for each.

use geoagents_gis::network::{
    build_network_graph, shortest_path, single_source_distances, NetworkGraph, RouteCostOptions,
};
use serde_json::Value;

fn coord(value: &Value) -> (f64, f64) {
    (value[0].as_f64().unwrap(), value[1].as_f64().unwrap())
}

fn node(graph: &NetworkGraph, value: &Value) -> usize {
    let (lon, lat) = coord(value);
    graph.find_node(lon, lat).unwrap_or_else(|| panic!("node {value} is not in the graph"))
}

#[test]
fn matches_networkx_on_random_networks() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/networkx_cases.json")).unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    assert!(cases.len() >= 30);
    let (mut paths_checked, mut ties_possible) = (0, 0);

    for (case_no, case) in cases.iter().enumerate() {
        let rows: Vec<_> =
            case["rows"].as_array().unwrap().iter().map(|r| r.as_object().unwrap().clone()).collect();
        let graph = build_network_graph(&rows, &RouteCostOptions::default());

        // Nodes in insertion order, rounded as Python rounds them.
        let expected_nodes: Vec<(f64, f64)> = case["nodes"].as_array().unwrap().iter().map(coord).collect();
        assert_eq!(graph.nodes(), expected_nodes.as_slice(), "case {case_no}: nodes");

        // Edges in the order networkx reports them.
        let edges: Vec<Value> = graph.edges().iter().map(|e| e.segment_id.clone()).collect();
        assert_eq!(&edges, case["edges"].as_array().unwrap(), "case {case_no}: edges");
        assert_eq!(graph.edge_count(), edges.len());

        for query in case["paths"].as_array().unwrap() {
            let (source, target) = (node(&graph, &query["source"]), node(&graph, &query["target"]));
            let expected: Option<Vec<usize>> =
                query["path"].as_array().map(|path| path.iter().map(|n| node(&graph, n)).collect());
            let found = shortest_path(&graph, source, target);
            assert_eq!(found, expected, "case {case_no}: path {} -> {}", query["source"], query["target"]);
            paths_checked += 1;
            if expected.is_some_and(|p| p.len() > 2) {
                ties_possible += 1;
            }
        }

        for area in case["areas"].as_array().unwrap() {
            let source = node(&graph, &area["source"]);
            let distances = single_source_distances(&graph, source, |edge| edge.weight);
            let expected_order: Vec<usize> =
                area["order"].as_array().unwrap().iter().map(|n| node(&graph, n)).collect();
            assert_eq!(distances.order, expected_order, "case {case_no}: settle order from {}", area["source"]);
            let dist: Vec<f64> = distances.order.iter().map(|n| distances.get(*n).unwrap()).collect();
            let expected_dist: Vec<f64> =
                area["dist"].as_array().unwrap().iter().map(|d| d.as_f64().unwrap()).collect();
            assert_eq!(dist, expected_dist, "case {case_no}: distances from {}", area["source"]);
        }
    }
    assert!(paths_checked >= 500 && ties_possible >= 100, "{paths_checked} paths, {ties_possible} multi-hop");
}
