//! Registration and argument validation: everything that is decided before
//! any query runs. These tests do not need a database.

mod common;

use common::{bbox, offline_ctx, run_err, LINES, POINTS, ZONES};
use geoagents_common::tools::validate_args;
use geoagents_common::{Registry, ToolResult};
use serde_json::{json, Value};

const TOOL_NAMES: [&str; 15] = [
    "spatial.centroid",
    "spatial.clip",
    "spatial.cluster_dbscan",
    "spatial.convex_hull",
    "spatial.count_within",
    "spatial.difference",
    "spatial.dissolve",
    "spatial.grid_stats",
    "spatial.measure",
    "spatial.nearest_neighbor",
    "spatial.overlay",
    "spatial.spatial_join",
    "spatial.topology_check",
    "spatial.voronoi",
    "spatial.within_distance",
];

#[test]
fn registers_every_tool() {
    let mut registry = Registry::default();
    geoagents_geoproc::register_all(&mut registry);
    assert_eq!(registry.names(), TOOL_NAMES);

    for tool in registry.list() {
        let schema = tool.input_schema();
        assert_eq!(schema["type"], "object", "{}", tool.name());
        assert!(!tool.description().is_empty());
        let properties = schema["properties"].as_object().expect("properties");
        for required in schema["required"].as_array().expect("required") {
            assert!(properties.contains_key(required.as_str().unwrap()), "{}: {required}", tool.name());
        }
        // Key order is part of the contract: the planner prompt is built from it.
        if let Some(bbox) = properties.get("bbox") {
            let keys: Vec<&String> = bbox.as_object().unwrap().keys().collect();
            assert_eq!(keys, ["type", "description", "properties", "required"], "{}", tool.name());
        }
    }
}

/// `fixtures/python_tools.json` is the catalog exported from the Python
/// tools (name, description, input_schema). The Rust catalog must be the
/// same text, key order included.
#[test]
fn catalog_is_identical_to_the_python_one() {
    let mut registry = Registry::default();
    geoagents_geoproc::register_all(&mut registry);
    let mut ours = registry.export_catalog(&[]);
    let mut theirs: Vec<Value> = serde_json::from_str(include_str!("fixtures/python_tools.json")).unwrap();
    assert_eq!(ours.len(), theirs.len());

    // In Python the enum of the aggregation functions comes from a set, whose
    // order changes from one process to another: compared as a set.
    let sort_enum = |catalog: &mut Vec<Value>| {
        let tool = catalog.iter_mut().find(|tool| tool["name"] == "spatial.dissolve").unwrap();
        let funcs = &mut tool["input_schema"]["properties"]["aggs"]["items"]["properties"]["func"]["enum"];
        funcs.as_array_mut().unwrap().sort_by_key(|func| func.as_str().unwrap().to_string());
    };
    sort_enum(&mut ours);
    sort_enum(&mut theirs);

    for (ours, theirs) in ours.iter().zip(&theirs) {
        assert_eq!(ours["name"], theirs["name"]);
        assert_eq!(ours["description"], theirs["description"], "{}", ours["name"]);
        // As text: equality of JSON objects ignores the order of the keys.
        assert_eq!(
            serde_json::to_string_pretty(&ours["input_schema"]).unwrap(),
            serde_json::to_string_pretty(&theirs["input_schema"]).unwrap(),
            "{}",
            ours["name"]
        );
    }
}

#[test]
fn schemas_match_the_python_tools() {
    let mut registry = Registry::default();
    geoagents_geoproc::register_all(&mut registry);
    let schema = |name: &str| registry.get(name).unwrap().input_schema();
    let keys = |value: &Value| value.as_object().unwrap().keys().cloned().collect::<Vec<_>>();

    assert_eq!(
        keys(&schema("spatial.within_distance")["properties"]),
        [
            "source_layer", "reference_layer", "distance_m", "bbox", "source_filters",
            "reference_filters", "include_min_distance", "limit"
        ]
    );
    assert_eq!(
        schema("spatial.within_distance")["required"],
        json!(["source_layer", "reference_layer", "distance_m"])
    );
    assert_eq!(
        schema("spatial.clip")["properties"]["clip_id"],
        json!({"description": "ID of the clip_layer feature used as the clip geometry."})
    );
    assert_eq!(
        schema("spatial.dissolve")["properties"]["aggs"],
        json!({
            "type": "array",
            "description": "Additional aggregations on numeric fields. Each entry: {\"field\": \"field_name\", \"func\": \"sum|avg|min|max\", \"alias\": \"result_name\"}.",
            "items": {
                "type": "object",
                "properties": {
                    "field": {"type": "string"},
                    "func": {"type": "string", "enum": ["sum", "avg", "min", "max"]},
                    "alias": {"type": "string"},
                },
                "required": ["field", "func"],
            },
        })
    );
    assert_eq!(
        schema("spatial.overlay")["properties"]["mode"],
        json!({
            "type": "string",
            "enum": ["intersect", "union", "difference"],
            "description": "Type of overlay operation.",
        })
    );
    assert_eq!(
        schema("spatial.grid_stats")["properties"]["bbox"],
        json!({
            "type": "object",
            "description": "Analysis area (WGS84). Required.",
            "properties": {
                "west": {"type": "number"}, "south": {"type": "number"},
                "east": {"type": "number"}, "north": {"type": "number"},
            },
            "required": ["west", "south", "east", "north"],
        })
    );
    assert_eq!(
        registry.get("spatial.measure").unwrap().description(),
        "Computes geometric metrics (length, area, perimeter) of the features of a layer. \
         Returns totals and statistics (min/max/avg) per feature or grouped by a field. \
         Measures are computed in meters/m² using ST_Length/ST_Area on geography (EPSG:4326)."
    );
    assert_eq!(validate_args(&schema("spatial.cluster_dbscan"), &json!({"layer": "x", "eps_m": 50})), None);
}

/// Calls the tool directly, without the schema validation of the runner.
async fn invoke(name: &str, args: Value) -> ToolResult {
    let ctx = offline_ctx();
    let tool = ctx.app.registry.get(name).expect("registered");
    tool.invoke(&ctx, args.as_object().unwrap()).await.unwrap_or_else(|err| ToolResult::err(format!("{err:#}")))
}

#[tokio::test]
async fn rejects_invalid_arguments() {
    let ctx = offline_ctx();
    let cases: Vec<(&str, Value, &str)> = vec![
        // spatial.count_within
        ("spatial.count_within", json!({"source_layer": "", "target_layer": POINTS}), "required"),
        ("spatial.count_within", json!({"source_layer": "ghost", "target_layer": POINTS}), "Unknown source_layer: ghost"),
        ("spatial.count_within", json!({"source_layer": ZONES, "target_layer": "ghost"}), "Unknown target_layer: ghost"),
        (
            "spatial.count_within",
            json!({"source_layer": ZONES, "target_layer": POINTS, "source_filters": {"hidden": "x"}}),
            "filter not allowed: hidden",
        ),
        (
            "spatial.count_within",
            json!({"source_layer": ZONES, "target_layer": POINTS, "target_filters": {"hidden": "x"}}),
            "filter not allowed: hidden",
        ),
        // spatial.spatial_join
        (
            "spatial.spatial_join",
            json!({"source_layer": POINTS, "join_layer": ZONES, "join_type": "invalid", "join_fields": ["name"]}),
            "join_type must be 'contains' or 'nearest'",
        ),
        (
            "spatial.spatial_join",
            json!({"source_layer": POINTS, "join_layer": ZONES, "join_type": "nearest", "join_fields": ["secret"]}),
            "join_field not allowed: secret",
        ),
        (
            "spatial.spatial_join",
            json!({"source_layer": POINTS, "join_layer": ZONES, "join_type": "nearest", "join_fields": []}),
            "join_fields must be a non-empty list",
        ),
        (
            "spatial.spatial_join",
            json!({"source_layer": POINTS, "join_layer": ZONES, "join_fields": ["name"], "source_filters": {"x": 1}}),
            "source_filters field not allowed: x",
        ),
        // spatial.clip
        ("spatial.clip", json!({"source_layer": LINES}), "Either clip_layer+clip_id or bbox is required"),
        ("spatial.clip", json!({"source_layer": LINES, "clip_layer": ZONES}), "clip_id is required"),
        ("spatial.clip", json!({"source_layer": LINES, "clip_layer": "ghost", "clip_id": 1}), "Unknown clip_layer: ghost"),
        (
            "spatial.clip",
            json!({"source_layer": LINES, "bbox": bbox(), "source_filters": {"x": 1}}),
            "source_filters field not allowed: x",
        ),
        // spatial.grid_stats
        ("spatial.grid_stats", json!({"layer": POINTS}), "bbox"),
        ("spatial.grid_stats", json!({"layer": POINTS, "bbox": bbox(), "filters": {"hidden": "x"}}), "filter not allowed: hidden"),
        // The id column is not filterable here unless the layer declares it.
        ("spatial.grid_stats", json!({"layer": POINTS, "bbox": bbox(), "filters": {"id": 1}}), "filter not allowed: id"),
        ("spatial.grid_stats", json!({"layer": POINTS, "bbox": bbox(), "agg_field": "weight"}), "agg_field not in layer fields: weight"),
        // spatial.difference
        ("spatial.difference", json!({"source_layer": ZONES, "subtract_layer": ZONES}), "source_id"),
        (
            "spatial.difference",
            json!({"source_layer": ZONES, "source_id": 1, "subtract_layer": ZONES, "subtract_filters": {"x": "y"}}),
            "subtract_filters field not allowed: x",
        ),
        ("spatial.difference", json!({"source_layer": ZONES, "source_id": 1, "subtract_layer": "ghost"}), "Unknown subtract_layer: ghost"),
        // spatial.cluster_dbscan
        ("spatial.cluster_dbscan", json!({"layer": POINTS, "eps_m": 0}), "eps_m must be greater than 0"),
        ("spatial.cluster_dbscan", json!({"layer": "ghost", "eps_m": 50}), "Unknown layer: ghost"),
        ("spatial.cluster_dbscan", json!({"layer": POINTS, "eps_m": 50, "filters": {"hidden": "x"}}), "filter not allowed: hidden"),
        // spatial.convex_hull
        ("spatial.convex_hull", json!({"layer": "ghost"}), "Unknown layer: ghost"),
        ("spatial.convex_hull", json!({"layer": ZONES, "filters": {"hidden": "x"}}), "filter not allowed: hidden"),
        // spatial.voronoi
        ("spatial.voronoi", json!({"layer": ZONES}), "spatial.voronoi requires a point layer, got geometry_kind='polygon'"),
        ("spatial.voronoi", json!({"layer": "ghost"}), "Unknown layer: ghost"),
        ("spatial.voronoi", json!({"layer": POINTS, "filters": {"hidden": "x"}}), "filter not allowed: hidden"),
        // spatial.measure
        ("spatial.measure", json!({"layer": LINES, "group_by": "secret"}), "group_by field not allowed: secret"),
        ("spatial.measure", json!({"layer": "ghost"}), "Unknown layer: ghost"),
        ("spatial.measure", json!({"layer": LINES, "filters": {"hidden": "x"}}), "filter not allowed: hidden"),
        // spatial.overlay
        ("spatial.overlay", json!({"layer_a": ZONES, "layer_b": ZONES, "mode": "magic"}), "mode must be one of: intersect, union, difference"),
        ("spatial.overlay", json!({"layer_a": "ghost", "layer_b": ZONES, "mode": "intersect"}), "Unknown layer_a: ghost"),
        ("spatial.overlay", json!({"layer_a": ZONES, "layer_b": "ghost", "mode": "intersect"}), "Unknown layer_b: ghost"),
        (
            "spatial.overlay",
            json!({"layer_a": ZONES, "layer_b": ZONES, "mode": "union", "filters_b": {"hidden": 1}}),
            "filter not allowed in layer_b: hidden",
        ),
        // spatial.nearest_neighbor
        (
            "spatial.nearest_neighbor",
            json!({"source_layer": POINTS, "neighbor_layer": ZONES, "neighbor_fields": ["secret"]}),
            "neighbor_field not allowed: secret",
        ),
        ("spatial.nearest_neighbor", json!({"source_layer": "ghost", "neighbor_layer": ZONES}), "Unknown source_layer: ghost"),
        (
            "spatial.nearest_neighbor",
            json!({"source_layer": POINTS, "neighbor_layer": ZONES, "source_filters": {"hidden": "x"}}),
            "source filter not allowed: hidden",
        ),
        (
            "spatial.nearest_neighbor",
            json!({"source_layer": POINTS, "neighbor_layer": ZONES, "neighbor_filters": {"hidden": "x"}}),
            "neighbor filter not allowed: hidden",
        ),
        // spatial.within_distance
        (
            "spatial.within_distance",
            json!({"source_layer": POINTS, "reference_layer": LINES, "distance_m": 0}),
            "distance_m must be greater than 0",
        ),
        (
            "spatial.within_distance",
            json!({"source_layer": "ghost", "reference_layer": LINES, "distance_m": 100}),
            "Unknown source_layer: ghost",
        ),
        (
            "spatial.within_distance",
            json!({"source_layer": POINTS, "reference_layer": LINES, "distance_m": 100, "source_filters": {"hidden": "x"}}),
            "source filter not allowed: hidden",
        ),
        (
            "spatial.within_distance",
            json!({"source_layer": POINTS, "reference_layer": LINES, "distance_m": 100, "reference_filters": {"hidden": "x"}}),
            "reference filter not allowed: hidden",
        ),
        // spatial.topology_check, spatial.centroid, spatial.dissolve
        ("spatial.topology_check", json!({"layer": "ghost"}), "Unknown layer: ghost"),
        ("spatial.centroid", json!({"layer": "ghost"}), "Unknown layer: ghost"),
        ("spatial.centroid", json!({"layer": ZONES, "filters": {"hidden": "x"}}), "filter not allowed: hidden"),
        ("spatial.dissolve", json!({"layer": ZONES, "dissolve_field": "secret"}), "dissolve_field not allowed: secret"),
        (
            "spatial.dissolve",
            json!({"layer": POINTS, "dissolve_field": "category", "aggs": [{"field": "name", "func": "median"}]}),
            "agg func must be one of: sum, avg, min, max",
        ),
        (
            "spatial.dissolve",
            json!({"layer": POINTS, "dissolve_field": "category", "aggs": [{"field": "weight", "func": "sum"}]}),
            "agg field not in layer fields: weight",
        ),
        ("spatial.dissolve", json!({"layer": POINTS, "dissolve_field": "category", "aggs": ["x"]}), "each agg must be an object"),
    ];
    for (name, args, expected) in cases {
        let error = run_err(&ctx, name, args.clone()).await;
        assert!(error.contains(expected), "{name} {args}: {error:?} does not contain {expected:?}");
    }
}

/// What the tools answer by themselves when the runner has not validated the
/// arguments against the schema.
#[tokio::test]
async fn tools_check_their_own_required_arguments() {
    let cases: Vec<(&str, Value, &str)> = vec![
        ("spatial.centroid", json!({}), "layer is required"),
        ("spatial.clip", json!({}), "source_layer is required"),
        ("spatial.cluster_dbscan", json!({"layer": POINTS}), "eps_m must be greater than 0"),
        ("spatial.count_within", json!({"source_layer": ZONES}), "source_layer and target_layer are required"),
        ("spatial.difference", json!({"source_layer": ZONES, "subtract_layer": ZONES}), "source_id is required"),
        ("spatial.dissolve", json!({"layer": ZONES}), "dissolve_field is required"),
        ("spatial.grid_stats", json!({"layer": POINTS}), "bbox is required"),
        ("spatial.nearest_neighbor", json!({"source_layer": POINTS}), "neighbor_layer is required"),
        ("spatial.overlay", json!({"layer_a": ZONES, "mode": "union"}), "layer_b is required"),
        ("spatial.spatial_join", json!({"source_layer": POINTS, "join_layer": ZONES}), "join_fields must be a non-empty list"),
        ("spatial.within_distance", json!({"source_layer": POINTS, "reference_layer": LINES}), "distance_m must be greater than 0"),
        ("spatial.centroid", json!({"layer": ZONES, "filters": [1]}), "filters must be an object"),
        ("spatial.measure", json!({"layer": ZONES, "filters": "x"}), "filters must be an object"),
        (
            "spatial.within_distance",
            json!({"source_layer": POINTS, "reference_layer": LINES, "distance_m": 5, "reference_filters": [1]}),
            "reference_filters must be an object",
        ),
        ("spatial.clip", json!({"source_layer": LINES, "bbox": bbox(), "source_filters": [1]}), "source_filters must be an object"),
        ("spatial.convex_hull", json!({"layer": ZONES, "bbox": {"west": 1}}), "bbox.south"),
    ];
    for (name, args, expected) in cases {
        let result = invoke(name, args.clone()).await;
        assert!(!result.ok, "{name} {args}");
        assert!(result.error.contains(expected), "{name} {args}: {:?}", result.error);
    }
}
