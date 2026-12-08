//! Example plans for the planner.
//!
//! They teach the STYLE of a plan: which tool answers each kind of question,
//! how steps are chained and which fields are written. A step carries only
//! what departs from the usual: `success_criteria` is set by the system with
//! the criterion of the tool, `depends_on` follows from the `$step:`
//! references and the rest of the fields have a default.
//!
//! Layer names ("demo_points", "demo_lines", "demo_polygons") and field names
//! are placeholders: the planner uses those of the real layers of the agent.

use once_cell::sync::Lazy;
use serde_json::{json, Value};

pub fn bbox() -> Value {
    json!({"west": -6.06, "south": 37.32, "east": -6.05, "north": 37.33})
}

pub fn map_context() -> Value {
    json!({"bbox": bbox(), "zoom": 18})
}

fn example(name: &str, description: &str, goal: &str, mut steps: Vec<Value>) -> Value {
    steps.push(json!({"type": "final"}));
    json!({
        "name": name,
        "description": description,
        "input": {"goal": goal, "map_context": map_context()},
        "output": {"steps": steps},
    })
}

fn step(step_id: &str, tool: &str, args: Value) -> Value {
    json!({"id": step_id, "type": "tool", "name": tool, "args": args})
}

fn step_with(step_id: &str, tool: &str, args: Value, extra: Value) -> Value {
    let mut step = step(step_id, tool, args);
    if let (Some(step), Value::Object(extra)) = (step.as_object_mut(), extra) {
        step.extend(extra);
    }
    step
}

/// The canonical examples, in the order they are shown to the planner.
pub static CANONICAL_PLANNER_EXAMPLES: Lazy<Vec<Value>> = Lazy::new(|| {
    let bbox = bbox();
    vec![
        example(
            "canonical_true_generic_overview",
            "Truly generic overview, no layer or operation named: the only case for context_pack",
            "What is in this area?",
            vec![step("s1", "spatial.context_pack", json!({"bbox": bbox, "zoom": 18, "profile": "compact"}))],
        ),
        example(
            "canonical_spatial_inventory",
            "Counts per layer: summary, not context_pack",
            "How many elements are there in this area? Show the split by layer",
            vec![step("s1", "spatial.summary", json!({"bbox": bbox}))],
        ),
        example(
            "canonical_simple_layer_query",
            "Listing one kind of element: query_layer with the filter that selects it",
            "List the distribution lines in this area",
            vec![step(
                "s1",
                "spatial.query_layer",
                json!({"layer": "demo_lines", "bbox": bbox, "filters": {"category": "distribution"}, "limit": 50}),
            )],
        ),
        example(
            "canonical_nearby_point",
            "Elements around a point: nearby",
            "Which points are within 250 m of the centre of this area?",
            vec![step(
                "s1",
                "spatial.nearby",
                json!({"layer": "demo_points", "point": {"lon": -6.055, "lat": 37.325}, "radius_m": 250, "limit": 50}),
            )],
        ),
        example(
            "canonical_multi_tool_with_references",
            "Two steps: look a feature up by name, then search around it with $step references",
            "Which points are within 100 m of the cabinet CAB-12?",
            vec![
                step(
                    "s1",
                    "spatial.query_layer",
                    json!({"layer": "demo_points", "filters": {"name": "CAB-12"}, "limit": 1}),
                ),
                step(
                    "s2",
                    "spatial.nearby",
                    json!({
                        "layer": "demo_points",
                        "point": {"lon": "$step:s1.data.items.0.lon", "lat": "$step:s1.data.items.0.lat"},
                        "radius_m": 100, "limit": 50,
                    }),
                ),
            ],
        ),
        example(
            "canonical_buffer_from_element",
            "Elements around a feature known by id: buffer with source_layer + source_id",
            "Which points are within 100 m of feature 5 of the lines layer?",
            vec![step(
                "s1",
                "spatial.buffer",
                json!({"target_layer": "demo_points", "buffer_m": 100, "source_layer": "demo_lines", "source_id": 5}),
            )],
        ),
        example(
            "canonical_intersects_with_filters",
            "Elements of one kind inside a named polygon: intersects with a filter on each side",
            "Which manholes are inside the zone Old Town?",
            vec![step(
                "s1",
                "spatial.intersects",
                json!({
                    "source_layer": "demo_points", "target_layer": "demo_polygons",
                    "source_filters": {"category": "manhole"}, "target_filters": {"name": "Old Town"},
                    "bbox": bbox, "limit": 100,
                }),
            )],
        ),
        example(
            "canonical_count_within",
            "How many of one kind per polygon: count_within with a filter on what is counted",
            "How many cabinets are there in each zone?",
            vec![step(
                "s1",
                "spatial.count_within",
                json!({
                    "source_layer": "demo_polygons", "target_layer": "demo_points",
                    "target_filters": {"category": "cabinet"}, "bbox": bbox,
                }),
            )],
        ),
        example(
            "canonical_aggregate_count_by_field",
            "Counts by category: aggregate, not query_layer",
            "How many lines are there of each category? Which one predominates?",
            vec![step(
                "s1",
                "spatial.aggregate",
                json!({"layer": "demo_lines", "group_by": ["category"], "bbox": bbox, "order_by": "count_desc"}),
            )],
        ),
        example(
            "canonical_aggregate_sum_field",
            "Sum or average of a numeric field by group: aggregate with aggs",
            "What is the total length per type of line in this area?",
            vec![step(
                "s1",
                "spatial.aggregate",
                json!({
                    "layer": "demo_lines", "group_by": ["category"],
                    "aggs": [{"field": "length_m", "func": "sum", "alias": "total_length"}],
                    "bbox": bbox, "order_by": "count_desc",
                }),
            )],
        ),
        example(
            "canonical_network_inventory_no_route",
            "A network question without origin and destination: summary plus an optional listing, no trace",
            "Give me an inventory of the network elements here",
            vec![
                step("s1", "spatial.summary", json!({"bbox": bbox})),
                step_with(
                    "s2",
                    "spatial.query_layer",
                    json!({"layer": "demo_lines", "bbox": bbox, "limit": 50}),
                    json!({"required": false}),
                ),
            ],
        ),
        example(
            "canonical_refuted_hypothesis_with_replan",
            "A step that tests a claim and asks for a new plan when it does not hold",
            "Check whether there is a network route between these two points; if not, look at the network around",
            vec![step_with(
                "s1",
                "spatial.network_trace",
                json!({
                    "layer": "demo_lines", "start_point": {"lon": -6.055, "lat": 37.325},
                    "end_point": {"lon": -6.056, "lat": 37.326},
                }),
                json!({
                    "hypothesis": "A network route joins the two points",
                    "success_criteria": {"path": "data.path_found", "equals": true},
                    "can_replan": true,
                }),
            )],
        ),
    ]
});
