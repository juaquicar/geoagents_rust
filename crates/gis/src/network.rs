//! Network graph of the route tools: construction from line segments, edge
//! costing and shortest paths.
//!
//! The Python version relies on `networkx`. Its observable behaviour is kept:
//! an undirected graph without parallel edges (a repeated pair of endpoints
//! overwrites the edge and keeps its position), nodes and neighbours in
//! insertion order, a bidirectional Dijkstra for point-to-point routes and a
//! single-source Dijkstra for service areas, both breaking ties by the order
//! in which nodes were reached.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeSet, BinaryHeap, HashMap};

use anyhow::{bail, Result};
use geoagents_common::util::{arg_f64, as_f64, truthy};
use geoagents_common::JsonMap;
use serde_json::Value;

use crate::support::{py_float, py_str};

const EARTH_RADIUS_M: f64 = 6_371_000.0;

/// Decimals of the node coordinates: endpoints closer than ~1 cm are one node.
const NODE_PRECISION: usize = 7;

pub fn haversine_m(lon1: f64, lat1: f64, lon2: f64, lat2: f64) -> f64 {
    let p1 = lat1.to_radians();
    let p2 = lat2.to_radians();
    let dp = (lat2 - lat1).to_radians();
    let dl = (lon2 - lon1).to_radians();
    let a = (dp / 2.0).sin().powi(2) + p1.cos() * p2.cos() * (dl / 2.0).sin().powi(2);
    2.0 * EARTH_RADIUS_M * a.sqrt().asin()
}

/// Python `round(value, 7)`: correctly rounded on the decimal expansion of
/// the float, which is what formatting with a fixed precision does.
fn round_coord(value: f64) -> f64 {
    format!("{value:.prec$}", prec = NODE_PRECISION).parse().unwrap_or(value)
}

/// Node of the graph for a coordinate.
pub fn node_key(lon: f64, lat: f64) -> (f64, f64) {
    (round_coord(lon), round_coord(lat))
}

// ── Cost options ───────────────────────────────────────────────────────────

/// How a route is costed and which segments are left out.
#[derive(Debug, Clone, PartialEq)]
pub struct RouteCostOptions {
    /// `length` or `cost`.
    pub metric: String,
    pub length_weight: f64,
    /// Multiplier by segment type.
    pub segment_type_costs: Vec<(String, f64)>,
    /// Fixed penalty by segment id.
    pub segment_penalties: Vec<(String, f64)>,
    /// Fixed penalty by segment type.
    pub segment_type_penalties: Vec<(String, f64)>,
    pub forbidden_segment_ids: BTreeSet<String>,
    pub forbidden_segment_types: BTreeSet<String>,
    pub max_segment_length_m: Option<f64>,
}

impl Default for RouteCostOptions {
    fn default() -> Self {
        RouteCostOptions {
            metric: "cost".to_string(),
            length_weight: 1.0,
            segment_type_costs: vec![],
            segment_penalties: vec![],
            segment_type_penalties: vec![],
            forbidden_segment_ids: BTreeSet::new(),
            forbidden_segment_types: BTreeSet::new(),
            max_segment_length_m: None,
        }
    }
}

fn lookup(mapping: &[(String, f64)], key: &str) -> Option<f64> {
    mapping.iter().find(|(k, _)| k == key).map(|(_, v)| *v)
}

/// A float mapping as a JSON object, in the order it was given.
pub fn mapping_json(mapping: &[(String, f64)]) -> Value {
    Value::Object(mapping.iter().map(|(k, v)| (k.clone(), geoagents_common::util::num(*v))).collect())
}

/// `{str(v).strip() for v in values if str(v).strip()}`.
fn parse_id_set(values: Option<&Value>) -> Result<BTreeSet<String>> {
    let Some(values) = values.filter(|v| truthy(v)) else { return Ok(BTreeSet::new()) };
    let items: Vec<String> = match values {
        Value::Array(items) => items.iter().map(py_str).collect(),
        // Python iterates the keys of a dict and the characters of a string.
        Value::Object(map) => map.keys().cloned().collect(),
        Value::String(text) => text.chars().map(String::from).collect(),
        other => bail!("restriction ids must be a list, got {other}"),
    };
    Ok(items.iter().map(|item| item.trim().to_string()).filter(|item| !item.is_empty()).collect())
}

/// `{str(k).strip(): float(v)}`, skipping what is not a number. A repeated
/// key keeps its first position and takes the last value.
fn parse_float_mapping(raw: Option<&Value>) -> Vec<(String, f64)> {
    let mut out: Vec<(String, f64)> = Vec::new();
    let Some(Value::Object(map)) = raw else { return out };
    for (key, value) in map {
        let key = key.trim();
        if key.is_empty() {
            continue;
        }
        let Some(number) = as_f64(value) else { continue };
        match out.iter_mut().find(|(k, _)| k == key) {
            Some(entry) => entry.1 = number,
            None => out.push((key.to_string(), number)),
        }
    }
    out
}

/// Cost options of a route / service area request.
pub fn parse_route_cost_options(args: &JsonMap) -> Result<RouteCostOptions> {
    let mut metric = match args.get("metric").filter(|v| truthy(v)) {
        Some(value) => py_str(value).trim().to_lowercase(),
        None => "cost".to_string(),
    };
    if metric != "length" && metric != "cost" {
        metric = "cost".to_string();
    }

    let length_weight = arg_f64(args, "length_weight", 1.0).clamp(0.0001, 1000.0);

    let restrictions = args.get("restrictions").filter(|v| truthy(v));
    if restrictions.is_some_and(|r| !r.is_object()) {
        bail!("restrictions must be an object");
    }
    let restriction = |key: &str| restrictions.and_then(|r| r.get(key));

    let max_segment_length_m = match restriction("max_segment_length_m") {
        None | Some(Value::Null) => None,
        Some(value) => Some(py_float(value)?.max(0.0)),
    };

    Ok(RouteCostOptions {
        metric,
        length_weight,
        segment_type_costs: parse_float_mapping(args.get("segment_type_costs")),
        segment_penalties: parse_float_mapping(args.get("segment_penalties")),
        segment_type_penalties: parse_float_mapping(args.get("segment_type_penalties")),
        forbidden_segment_ids: parse_id_set(restriction("forbidden_segment_ids"))?,
        forbidden_segment_types: parse_id_set(restriction("forbidden_segment_types"))?,
        max_segment_length_m,
    })
}

/// Cost of traversing a segment.
pub fn compute_edge_cost(length_m: f64, segment_id: &Value, segment_type: &Value, options: &RouteCostOptions) -> f64 {
    let id_key = py_str(segment_id);
    let type_key = if segment_type.is_null() { String::new() } else { py_str(segment_type) };

    let mut cost = length_m;
    if options.metric == "cost" {
        cost *= options.length_weight;
        if !type_key.is_empty() {
            cost *= lookup(&options.segment_type_costs, &type_key).unwrap_or(1.0);
        }
        cost += lookup(&options.segment_penalties, &id_key).unwrap_or(0.0);
        if !type_key.is_empty() {
            cost += lookup(&options.segment_type_penalties, &type_key).unwrap_or(0.0);
        }
    }
    cost.max(0.0)
}

// ── Graph ──────────────────────────────────────────────────────────────────

/// A network segment between two nodes.
#[derive(Debug, Clone, PartialEq)]
pub struct Edge {
    pub a: usize,
    pub b: usize,
    /// Cost of the segment with the options the graph was built with.
    pub weight: f64,
    pub segment_id: Value,
    pub segment_name: Value,
    pub segment_type: Value,
    pub length_m: f64,
    pub geom_geojson: Value,
}

/// Undirected graph of network segments. Nodes are indices into `nodes`.
#[derive(Debug, Default)]
pub struct NetworkGraph {
    /// (lon, lat) of each node, in insertion order.
    nodes: Vec<(f64, f64)>,
    index: HashMap<(u64, u64), usize>,
    /// Per node, (neighbour, edge) in the order the neighbours were connected.
    adj: Vec<Vec<(usize, usize)>>,
    edges: Vec<Edge>,
}

fn coord_bits(value: f64) -> u64 {
    // 0.0 and -0.0 are the same node.
    if value == 0.0 { 0.0f64.to_bits() } else { value.to_bits() }
}

impl NetworkGraph {
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// (lon, lat) of a node.
    pub fn node(&self, node: usize) -> (f64, f64) {
        self.nodes[node]
    }

    pub fn nodes(&self) -> &[(f64, f64)] {
        &self.nodes
    }

    /// Node at a coordinate, if any.
    pub fn find_node(&self, lon: f64, lat: f64) -> Option<usize> {
        let (lon, lat) = node_key(lon, lat);
        self.index.get(&(coord_bits(lon), coord_bits(lat))).copied()
    }

    fn add_node(&mut self, key: (f64, f64)) -> usize {
        let bits = (coord_bits(key.0), coord_bits(key.1));
        if let Some(node) = self.index.get(&bits) {
            return *node;
        }
        self.nodes.push(key);
        self.adj.push(Vec::new());
        self.index.insert(bits, self.nodes.len() - 1);
        self.nodes.len() - 1
    }

    /// Adds a segment, or replaces the one between the same two nodes.
    fn add_edge(&mut self, edge: Edge) {
        let (a, b) = (edge.a, edge.b);
        if let Some(&(_, existing)) = self.adj[a].iter().find(|(nbr, _)| *nbr == b) {
            self.edges[existing] = edge;
            return;
        }
        self.edges.push(edge);
        let id = self.edges.len() - 1;
        self.adj[a].push((b, id));
        if a != b {
            self.adj[b].push((a, id));
        }
    }

    /// The segment between two nodes.
    pub fn edge_between(&self, a: usize, b: usize) -> Option<&Edge> {
        self.adj[a].iter().find(|(nbr, _)| *nbr == b).map(|(_, id)| &self.edges[*id])
    }

    /// Every segment once, in the order `networkx` reports the edges of an
    /// undirected graph: by node, then by neighbour, skipping the neighbours
    /// already visited as nodes. Sums over the edges depend on this order.
    pub fn edges(&self) -> Vec<&Edge> {
        let mut seen = vec![false; self.nodes.len()];
        let mut out = Vec::with_capacity(self.edges.len());
        for (node, neighbours) in self.adj.iter().enumerate() {
            for (nbr, id) in neighbours {
                if !seen[*nbr] {
                    out.push(&self.edges[*id]);
                }
            }
            seen[node] = true;
        }
        out
    }

    /// Closest node to a point and its distance in metres. The first one wins a tie.
    pub fn nearest_node(&self, lon: f64, lat: f64) -> Option<(usize, f64)> {
        let mut best: Option<(usize, f64)> = None;
        for (node, (node_lon, node_lat)) in self.nodes.iter().enumerate() {
            let d = haversine_m(lon, lat, *node_lon, *node_lat);
            // Negated comparison: a NaN distance never becomes the best one
            // once there is a candidate, but can be the first.
            if best.is_none_or(|(_, best_d)| d < best_d) {
                best = Some((node, d));
            }
        }
        best
    }
}

/// Builds the graph from segment rows (`id`, `name`, `segment_type`,
/// `start_lon`, `start_lat`, `end_lon`, `end_lat`, `length_m`, `geom_geojson`),
/// leaving out the segments the restrictions forbid.
pub fn build_network_graph(rows: &[JsonMap], options: &RouteCostOptions) -> NetworkGraph {
    let mut graph = NetworkGraph::default();
    let null = Value::Null;

    for row in rows {
        let coord = |key: &str| row.get(key).and_then(as_f64);
        let (Some(start_lon), Some(start_lat), Some(end_lon), Some(end_lat)) =
            (coord("start_lon"), coord("start_lat"), coord("end_lon"), coord("end_lat"))
        else {
            continue;
        };

        let length_m = row.get("length_m").filter(|v| truthy(v)).and_then(as_f64).unwrap_or(0.0);
        let segment_id = row.get("id").unwrap_or(&null);
        let segment_type = row.get("segment_type").unwrap_or(&null);

        if options.forbidden_segment_ids.contains(&py_str(segment_id)) {
            continue;
        }
        if !segment_type.is_null() && options.forbidden_segment_types.contains(&py_str(segment_type)) {
            continue;
        }
        if options.max_segment_length_m.is_some_and(|max| length_m > max) {
            continue;
        }

        let a = graph.add_node(node_key(start_lon, start_lat));
        let b = graph.add_node(node_key(end_lon, end_lat));
        graph.add_edge(Edge {
            a,
            b,
            weight: compute_edge_cost(length_m, segment_id, segment_type, options),
            segment_id: segment_id.clone(),
            segment_name: row.get("name").cloned().unwrap_or(Value::Null),
            segment_type: segment_type.clone(),
            length_m,
            geom_geojson: row.get("geom_geojson").cloned().unwrap_or(Value::Null),
        });
    }
    graph
}

// ── Shortest paths ─────────────────────────────────────────────────────────

/// Heap entry `(distance, push counter, node)`: the smallest distance first
/// and, on a tie, the node that was pushed first.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Entry(f64, u64, usize);

impl Eq for Entry {}

impl Ord for Entry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0).then(self.1.cmp(&other.1))
    }
}

impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Distances from a node to every node it reaches.
#[derive(Debug, Clone)]
pub struct Distances {
    /// Reached nodes in the order they were settled (increasing distance).
    pub order: Vec<usize>,
    dist: Vec<Option<f64>>,
}

impl Distances {
    pub fn get(&self, node: usize) -> Option<f64> {
        self.dist.get(node).copied().flatten()
    }
}

/// Single-source Dijkstra over the whole component of `source`.
pub fn single_source_distances(
    graph: &NetworkGraph,
    source: usize,
    weight: impl Fn(&Edge) -> f64,
) -> Distances {
    let n = graph.node_count();
    let mut dist: Vec<Option<f64>> = vec![None; n];
    let mut seen: Vec<Option<f64>> = vec![None; n];
    let mut order = Vec::new();
    let mut counter = 0u64;
    let mut fringe = BinaryHeap::new();

    seen[source] = Some(0.0);
    fringe.push(Reverse(Entry(0.0, counter, source)));

    while let Some(Reverse(Entry(dist_v, _, v))) = fringe.pop() {
        if dist[v].is_some() {
            continue;
        }
        dist[v] = Some(dist_v);
        order.push(v);
        for (u, edge) in &graph.adj[v] {
            if dist[*u].is_some() {
                continue;
            }
            let vu_dist = dist_v + weight(&graph.edges[*edge]);
            if seen[*u].is_none_or(|seen_u| vu_dist < seen_u) {
                seen[*u] = Some(vu_dist);
                counter += 1;
                fringe.push(Reverse(Entry(vu_dist, counter, *u)));
            }
        }
    }
    Distances { order, dist }
}

/// Shortest path between two nodes by edge weight, as a list of nodes, or
/// None when they are not connected. Bidirectional Dijkstra, alternating one
/// step forward and one backward, as `networkx.shortest_path` does: among
/// routes of equal cost it returns the same one.
pub fn shortest_path(graph: &NetworkGraph, source: usize, target: usize) -> Option<Vec<usize>> {
    if source == target {
        return Some(vec![source]);
    }
    let n = graph.node_count();
    // Index 0 = forward search (from the source), 1 = backward (from the target).
    let mut dists: [Vec<Option<f64>>; 2] = [vec![None; n], vec![None; n]];
    let mut seen: [Vec<Option<f64>>; 2] = [vec![None; n], vec![None; n]];
    let mut preds: [Vec<Option<usize>>; 2] = [vec![None; n], vec![None; n]];
    let mut fringe: [BinaryHeap<Reverse<Entry>>; 2] = [BinaryHeap::new(), BinaryHeap::new()];
    let mut counter = 0u64;

    seen[0][source] = Some(0.0);
    seen[1][target] = Some(0.0);
    fringe[0].push(Reverse(Entry(0.0, counter, source)));
    counter += 1;
    fringe[1].push(Reverse(Entry(0.0, counter, target)));

    let mut final_dist: Option<f64> = None;
    let mut meet_node: Option<usize> = None;
    let mut direction = 1usize;

    while !fringe[0].is_empty() && !fringe[1].is_empty() {
        direction = 1 - direction;
        let Reverse(Entry(dist, _, v)) = fringe[direction].pop().expect("non-empty fringe");
        if dists[direction][v].is_some() {
            continue;
        }
        dists[direction][v] = Some(dist);
        if dists[1 - direction][v].is_some() {
            // Settled from both sides: the best meeting point found is final.
            let meet = meet_node?;
            let mut path = Vec::new();
            let mut current = Some(meet);
            while let Some(node) = current {
                path.push(node);
                current = preds[0][node];
            }
            path.reverse();
            let mut current = preds[1][meet];
            while let Some(node) = current {
                path.push(node);
                current = preds[1][node];
            }
            return Some(path);
        }

        for (w, edge) in &graph.adj[v] {
            let w = *w;
            if dists[direction][w].is_some() {
                continue;
            }
            let vw_length = dist + graph.edges[*edge].weight;
            if seen[direction][w].is_none_or(|seen_w| vw_length < seen_w) {
                seen[direction][w] = Some(vw_length);
                counter += 1;
                fringe[direction].push(Reverse(Entry(vw_length, counter, w)));
                preds[direction][w] = Some(v);
                if let Some(other) = seen[1 - direction][w] {
                    let total = vw_length + other;
                    if final_dist.is_none_or(|best| best > total) {
                        final_dist = Some(total);
                        meet_node = Some(w);
                    }
                }
            }
        }
    }
    None
}

// ── Service area ───────────────────────────────────────────────────────────

/// Nodes within the limits from an origin.
#[derive(Debug, Clone)]
pub struct ServiceArea {
    /// Reachable nodes, closest (by cost) first.
    pub reachable_nodes: Vec<usize>,
    reachable: Vec<bool>,
    /// Cost from the origin to every connected node.
    pub cost_distances: Distances,
}

impl ServiceArea {
    pub fn contains(&self, node: usize) -> bool {
        self.reachable.get(node).copied().unwrap_or(false)
    }
}

/// Nodes whose cost from the origin is within `max_cost` and whose network
/// distance is within `max_distance_m` (each limit only if given).
pub fn compute_service_area(
    graph: &NetworkGraph,
    origin_node: usize,
    max_cost: Option<f64>,
    max_distance_m: Option<f64>,
) -> ServiceArea {
    let cost_distances = single_source_distances(graph, origin_node, |edge| edge.weight);
    let distance_limits =
        max_distance_m.map(|_| single_source_distances(graph, origin_node, |edge| edge.length_m));

    let mut reachable = vec![false; graph.node_count()];
    let mut reachable_nodes = Vec::new();
    for node in &cost_distances.order {
        let cost = cost_distances.get(*node).unwrap_or(f64::INFINITY);
        if max_cost.is_some_and(|max| cost > max) {
            continue;
        }
        if let Some(max) = max_distance_m {
            let distance = distance_limits.as_ref().and_then(|d| d.get(*node)).unwrap_or(f64::INFINITY);
            // Negated on purpose: a NaN distance is out, as in Python.
            if !(distance <= max) {
                continue;
            }
        }
        reachable[*node] = true;
        reachable_nodes.push(*node);
    }
    ServiceArea { reachable_nodes, reachable, cost_distances }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn rows(value: Value) -> Vec<JsonMap> {
        value.as_array().unwrap().iter().map(|r| r.as_object().unwrap().clone()).collect()
    }

    fn options(value: Value) -> RouteCostOptions {
        parse_route_cost_options(value.as_object().unwrap()).unwrap()
    }

    fn seg(id: i64, kind: &str, a: (f64, f64), b: (f64, f64), length_m: f64) -> Value {
        json!({"id": id, "name": format!("s{id}"), "segment_type": kind,
               "start_lon": a.0, "start_lat": a.1, "end_lon": b.0, "end_lat": b.1, "length_m": length_m})
    }

    #[test]
    fn cost_prefers_type_multiplier() {
        let rows = rows(json!([
            seg(1, "slow", (-6.0, 37.0), (-6.0, 37.001), 100.0),
            seg(2, "slow", (-6.0, 37.001), (-6.0, 37.002), 100.0),
            seg(3, "fiber", (-6.0, 37.0), (-6.0, 37.002), 220.0),
        ]));
        let graph = build_network_graph(
            &rows,
            &options(json!({"metric": "cost", "segment_type_costs": {"slow": 2.0, "fiber": 0.5}})),
        );
        let a = graph.find_node(-6.0, 37.0).unwrap();
        let b = graph.find_node(-6.0, 37.001).unwrap();
        let c = graph.find_node(-6.0, 37.002).unwrap();
        // fiber: 220 * 0.5 = 110; slow A-B: 100 * 2.0 = 200
        assert_eq!(graph.edge_between(a, c).unwrap().weight, 110.0);
        assert_eq!(graph.edge_between(a, b).unwrap().weight, 200.0);
        let path = shortest_path(&graph, a, c).unwrap();
        assert_eq!(path, vec![a, c]);
    }

    #[test]
    fn restrictions_remove_segments() {
        let rows = rows(json!([seg(10, "duct", (-6.0, 37.0), (-6.001, 37.0), 120.0)]));
        let graph = build_network_graph(&rows, &options(json!({"restrictions": {"forbidden_segment_ids": [10]}})));
        assert_eq!(graph.edge_count(), 0);
        assert_eq!(graph.node_count(), 0);

        let graph =
            build_network_graph(&rows, &options(json!({"restrictions": {"forbidden_segment_types": ["duct"]}})));
        assert_eq!(graph.edge_count(), 0);
        let graph = build_network_graph(&rows, &options(json!({"restrictions": {"max_segment_length_m": 100}})));
        assert_eq!(graph.edge_count(), 0);
        let graph = build_network_graph(&rows, &options(json!({"restrictions": {"max_segment_length_m": 120}})));
        assert_eq!(graph.edge_count(), 1);
    }

    #[test]
    fn service_area_respects_cost_and_distance_limits() {
        let rows = rows(json!([
            seg(1, "fiber", (-6.0, 37.0), (-6.001, 37.0), 120.0),
            seg(2, "fiber", (-6.001, 37.0), (-6.002, 37.0), 120.0),
            seg(3, "fiber", (-6.002, 37.0), (-6.003, 37.0), 120.0),
        ]));
        let graph = build_network_graph(&rows, &options(json!({"metric": "length"})));
        let origin = graph.find_node(-6.0, 37.0).unwrap();

        // 240 m reaches A, B and C, but not D (360 m).
        let area = compute_service_area(&graph, origin, Some(9999.0), Some(240.0));
        assert_eq!(area.reachable_nodes.len(), 3);
        assert!(area.contains(graph.find_node(-6.002, 37.0).unwrap()));
        assert!(!area.contains(graph.find_node(-6.003, 37.0).unwrap()));

        // A cost of 100 only reaches the origin.
        let area = compute_service_area(&graph, origin, Some(100.0), None);
        assert_eq!(area.reachable_nodes, vec![origin]);
        assert_eq!(area.cost_distances.get(origin), Some(0.0));
    }

    #[test]
    fn edge_cost_combines_weights_and_penalties() {
        let opts = options(json!({
            "length_weight": 2,
            "segment_type_costs": {"fiber": 0.5, "bad": "x"},
            "segment_penalties": {"7": 10},
            "segment_type_penalties": {"fiber": 3},
        }));
        assert_eq!(opts.segment_type_costs, vec![("fiber".to_string(), 0.5)]);
        // 100 * 2 * 0.5 + 10 + 3
        assert_eq!(compute_edge_cost(100.0, &json!(7), &json!("fiber"), &opts), 113.0);
        // Without a type only the id penalty applies.
        assert_eq!(compute_edge_cost(100.0, &json!(7), &Value::Null, &opts), 210.0);
        // With metric=length the cost is the length.
        let by_length = options(json!({"metric": "LENGTH", "length_weight": 5}));
        assert_eq!(compute_edge_cost(100.0, &json!(7), &json!("fiber"), &by_length), 100.0);
        // Unknown metrics fall back to cost; the weight is clamped.
        let fallback = options(json!({"metric": "time", "length_weight": 99999}));
        assert_eq!((fallback.metric.as_str(), fallback.length_weight), ("cost", 1000.0));
    }

    #[test]
    fn repeated_endpoints_overwrite_the_edge() {
        let rows = rows(json!([
            seg(1, "a", (0.0, 0.0), (0.001, 0.0), 100.0),
            seg(2, "a", (0.001, 0.0), (0.002, 0.0), 100.0),
            // Same endpoints as segment 1, reversed: replaces it in place.
            seg(3, "a", (0.001, 0.0), (0.0, 0.0), 50.0),
            // Rows without coordinates are skipped.
            json!({"id": 4, "start_lon": null, "start_lat": 0, "end_lon": 0, "end_lat": 0, "length_m": 1}),
        ]));
        let graph = build_network_graph(&rows, &RouteCostOptions::default());
        assert_eq!((graph.node_count(), graph.edge_count()), (3, 2));
        let ids: Vec<&Value> = graph.edges().iter().map(|e| &e.segment_id).collect();
        assert_eq!(ids, vec![&json!(3), &json!(2)]);
    }

    #[test]
    fn nodes_merge_at_seven_decimals() {
        assert_eq!(node_key(-6.00000004, 37.00000006), (-6.0, 37.0000001));
        let rows = rows(json!([
            seg(1, "a", (0.0, 0.0), (0.001, 0.0), 100.0),
            seg(2, "a", (0.00100000004, 0.0), (0.002, 0.0), 100.0),
        ]));
        let graph = build_network_graph(&rows, &RouteCostOptions::default());
        assert_eq!(graph.node_count(), 3);
    }

    #[test]
    fn shortest_path_handles_ties_and_disconnection() {
        // A square with two routes of equal cost from A to C, plus an island.
        let rows = rows(json!([
            seg(1, "a", (0.0, 0.0), (0.001, 0.0), 100.0),     // A-B
            seg(2, "a", (0.001, 0.0), (0.001, 0.001), 100.0), // B-C
            seg(3, "a", (0.0, 0.0), (0.0, 0.001), 100.0),     // A-D
            seg(4, "a", (0.0, 0.001), (0.001, 0.001), 100.0), // D-C
            seg(5, "a", (1.0, 1.0), (1.001, 1.0), 100.0),     // island
        ]));
        let graph = build_network_graph(&rows, &RouteCostOptions::default());
        let a = graph.find_node(0.0, 0.0).unwrap();
        let b = graph.find_node(0.001, 0.0).unwrap();
        let c = graph.find_node(0.001, 0.001).unwrap();
        let island = graph.find_node(1.0, 1.0).unwrap();

        // networkx returns A-B-C here (verified against networkx 3.7): the
        // forward search reaches B before D and the backward one meets it there.
        assert_eq!(shortest_path(&graph, a, c).unwrap(), vec![a, b, c]);
        assert_eq!(shortest_path(&graph, a, a).unwrap(), vec![a]);
        assert_eq!(shortest_path(&graph, a, island), None);

        let distances = single_source_distances(&graph, a, |e| e.weight);
        assert_eq!(distances.order.len(), 4);
        assert_eq!(distances.get(c), Some(200.0));
        assert_eq!(distances.get(island), None);
    }

    #[test]
    fn nearest_node_and_haversine() {
        let rows = rows(json!([seg(1, "a", (-6.0, 37.0), (-6.0, 37.001), 111.0)]));
        let graph = build_network_graph(&rows, &RouteCostOptions::default());
        let (node, d) = graph.nearest_node(-6.0, 37.0009).unwrap();
        assert_eq!(graph.node(node), (-6.0, 37.001));
        assert!((d - 11.12).abs() < 0.01, "{d}");
        assert!((haversine_m(-6.0, 37.0, -6.0, 37.001) - 111.19).abs() < 0.01);
        assert!(NetworkGraph::default().nearest_node(0.0, 0.0).is_none());
    }
}
