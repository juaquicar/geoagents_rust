//! Synthesizer. Port of agents_llm/synthesizer.py.
//!
//! Turns the results of the executed tools into facts (texts and structured
//! data) and asks the LLM for the final answer, based strictly on them.

use anyhow::Result;
use geoagents_common::util::truncate_chars;
use geoagents_common::{Ctx, JsonMap};
use once_cell::sync::Lazy;
use serde_json::{json, Value};

use crate::client::{chat_completion_json, ChatRequest};
use crate::pyfmt::{
    as_number, dumps_compact, dumps_spaced, first_truthy, fixed, fixed_value, get, get_default, get_or, is_int,
    py_float, py_repr, py_str, py_str_opt, py_sum, round_float, thousands, thousands_value, truthy,
};
use crate::schemas::synthesis_schema;

/// Character for character the prompt of the Python version.
pub const SYNTHESIZER_SYSTEM_PROMPT: &str = include_str!("prompts/synthesizer_system.txt");

const LANGUAGE_NAMES: [(&str, &str); 10] = [
    ("es", "Spanish"),
    ("en", "English"),
    ("fr", "French"),
    ("de", "German"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("ca", "Catalan"),
    ("gl", "Galician"),
    ("eu", "Basque"),
    ("nl", "Dutch"),
];

/// Language of the answer: the one asked for in the run, or `default`
/// (AGENTS_RESPONSE_LANGUAGE). Accepts a code ("es", "en-GB") or a name;
/// "auto" follows the language of the goal.
pub fn answer_language(requested: &str, default: &str) -> String {
    let value = [requested, default, "auto"].into_iter().find(|v| !v.is_empty()).unwrap_or("auto").trim();
    if value.eq_ignore_ascii_case("auto") {
        return "auto".to_string();
    }
    let code = value.to_lowercase().replace('_', "-");
    let code = code.split('-').next().unwrap_or("");
    LANGUAGE_NAMES
        .iter()
        .find(|(known, _)| *known == code)
        .map(|(_, name)| name.to_string())
        .unwrap_or_else(|| value.to_string())
}

// Keys with geometry: they weigh a lot and the synthesizer does not need them.
const GEOMETRY_KEYS: [&str; 6] = ["geom", "geometry", "geojson", "geom_geojson", "hull_geom", "wkt"];
const MAX_TEXT_CHARS: usize = 200;
const MAX_NESTED_ITEMS: usize = 20;
/// Cap of JSON characters per list sent to the LLM.
const LIST_CHAR_BUDGET: usize = 8000;
const DEFAULT_MAX_ITEMS: i64 = 25;

/// Elements per list the synthesizer sees, for the functions that do not
/// receive the settings: AGENTS_SYNTHESIZER_MAX_ITEMS of the environment.
fn env_max_items() -> usize {
    let value = std::env::var("AGENTS_SYNTHESIZER_MAX_ITEMS").ok().and_then(|v| v.trim().parse::<i64>().ok());
    value.unwrap_or(DEFAULT_MAX_ITEMS).max(1) as usize
}

static EMPTY_MAP: Lazy<JsonMap> = Lazy::new(JsonMap::new);

/// `value or {}`.
fn as_map(value: Option<&Value>) -> &JsonMap {
    value.and_then(Value::as_object).unwrap_or(&EMPTY_MAP)
}

/// `value or []`.
fn as_list(value: Option<&Value>) -> &[Value] {
    value.and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])
}

/// `data.get(a) or data.get(b) or ... or []`.
fn list_of<'a>(data: &'a JsonMap, keys: &[&str]) -> &'a [Value] {
    let candidates: Vec<Option<&Value>> = keys.iter().map(|key| data.get(*key)).collect();
    as_list(first_truthy(&candidates))
}

fn data_of(step: &Value) -> &JsonMap {
    as_map(step.get("data"))
}

/// `str(d.get(key, default))`.
fn text(map: &JsonMap, key: &str, default: &str) -> String {
    map.get(key).map(py_str).unwrap_or_else(|| default.to_string())
}

/// `str(d.get(key))`.
fn shown(map: &JsonMap, key: &str) -> String {
    py_str_opt(map.get(key))
}

/// `item.get("name") or item.get("label") or str(item.get("id", ""))`.
fn display_name(item: &Value) -> String {
    let item = as_map(Some(item));
    match first_truthy(&[item.get("name"), item.get("label")]).filter(|v| truthy(v)) {
        Some(name) => py_str(name),
        None => text(item, "id", ""),
    }
}

fn first(items: &[Value], n: usize) -> &[Value] {
    &items[..items.len().min(n)]
}

/// `items[1:n]`.
fn rest(items: &[Value], n: usize) -> &[Value] {
    if items.len() <= 1 {
        &[]
    } else {
        &items[1..items.len().min(n)]
    }
}

/// `data.get("count_total")`, then `count`, then the number of items.
fn total_of(data: &JsonMap, items: &[Value]) -> Value {
    get(data, "count_total").or_else(|| get(data, "count")).cloned().unwrap_or_else(|| json!(items.len()))
}

/// Removes geometries and nulls, rounds decimals and shortens long texts.
fn slim(value: &Value) -> Value {
    match value {
        Value::Number(n) if n.is_f64() => {
            geoagents_common::util::num(round_float(n.as_f64().unwrap_or(0.0), 6))
        }
        Value::String(s) if s.chars().count() > MAX_TEXT_CHARS => {
            Value::String(format!("{}…", truncate_chars(s, MAX_TEXT_CHARS)))
        }
        Value::Object(map) => Value::Object(
            map.iter()
                .filter(|(key, item)| !GEOMETRY_KEYS.contains(&key.as_str()) && !item.is_null())
                .map(|(key, item)| (key.clone(), slim(item)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(first(items, MAX_NESTED_ITEMS).iter().map(slim).collect()),
        other => other.clone(),
    }
}

/// Puts in `fact[key]` the list the LLM will see and says whether it is
/// complete: `listed` elements out of `listed_total`, `list_complete` when
/// none is missing. This way the answer can name every result, or warn that
/// it only shows a part, instead of passing a sample off as the total.
fn listing(mut fact: Value, key: &str, items: &[Value], total: Option<&Value>, max_items: usize) -> Value {
    let mut listed: Vec<Value> = Vec::new();
    let mut used = 0;
    for item in first(items, max_items) {
        let slimmed = slim(item);
        used += dumps_spaced(&slimmed).chars().count();
        if !listed.is_empty() && used > LIST_CHAR_BUDGET {
            break;
        }
        listed.push(slimmed);
    }

    let total = total
        .filter(|t| !t.is_boolean() && is_int(t))
        .and_then(Value::as_i64)
        .filter(|t| *t >= items.len() as i64)
        .unwrap_or(items.len() as i64);

    let count = listed.len() as i64;
    fact[key] = Value::Array(listed);
    fact["listed"] = json!(count);
    fact["listed_total"] = json!(total);
    fact["list_complete"] = json!(count >= total);
    fact
}

// ── Facts as text ──────────────────────────────────────────────────────────

fn facts_from_spatial_summary(data: &JsonMap) -> Vec<String> {
    let layers = as_list(data.get("layers"));
    let mut facts = vec![format!("spatial.summary queried {} layers in the analyzed bbox.", layers.len())];
    for layer in layers {
        let layer = as_map(Some(layer));
        let name = text(layer, "name", "");
        facts.push(format!("Layer '{name}' contains {} features within the bbox.", text(layer, "count", "0")));
        for geom in as_list(layer.get("geom_types")) {
            let geom = as_map(Some(geom));
            if let (Some(geom_type), Some(n)) = (get(geom, "geom_type"), get(geom, "n")) {
                facts.push(format!("'{name}' has {} geometries of type {}.", py_str(n), py_str(geom_type)));
            }
        }
    }
    facts
}

fn facts_from_context_pack(data: &JsonMap) -> Vec<String> {
    let mut facts = Vec::new();
    let executive = as_map(data.get("executive_summary"));
    if !executive.is_empty() {
        facts.push(format!(
            "spatial.context_pack detected {} features in total.",
            text(executive, "total_features_detected", "0")
        ));
        facts.push(format!(
            "{} layers were queried and {} contained features.",
            text(executive, "total_layers_consulted", "0"),
            text(executive, "non_empty_layers", "0")
        ));
    }
    for highlight in first(as_list(data.get("highlights")), 5) {
        facts.push(format!("Highlight: {}", py_str(highlight)));
    }
    facts
}

/// Names of the two sides of an intersection and the type of its geometry.
fn intersection_parts(item: &Value) -> (Value, Value, Value) {
    let item = as_map(Some(item));
    (
        get_or(item, &["source_name", "source_label", "left_name", "source_id"]),
        get_or(item, &["target_name", "target_label", "right_name", "target_id"]),
        get_or(item, &["intersection_geom_type", "geom_type", "geometry_type"]),
    )
}

fn facts_from_intersects(data: &JsonMap) -> Vec<String> {
    let mut facts = vec![format!(
        "spatial.intersects found {} intersections between '{}' and '{}'.",
        text(data, "count_total", "0"),
        text(data, "source_layer", ""),
        text(data, "target_layer", "")
    )];
    for item in first(as_list(data.get("items")), 10) {
        let (source, target, geom_type) = intersection_parts(item);
        if truthy(&source) && truthy(&target) {
            let (source, target) = (py_str(&source), py_str(&target));
            facts.push(if truthy(&geom_type) {
                format!(
                    "Intersection detected between '{source}' and '{target}' with resulting geometry {}.",
                    py_str(&geom_type)
                )
            } else {
                format!("Intersection detected between '{source}' and '{target}'.")
            });
        }
    }
    facts
}

fn facts_from_nearby(data: &JsonMap) -> Vec<String> {
    let layer = text(data, "layer", "");
    let point = as_map(data.get("point"));
    let items = list_of(data, &["items", "features", "results"]);
    let count_total = total_of(data, items);
    let radius = get(data, "radius_m").map(|r| format!(" (radius {} m)", py_str(r))).unwrap_or_default();

    let mut facts = vec![format!(
        "spatial.nearby found {} features in layer '{layer}'{radius} around point ({}, {}).",
        py_str(&count_total),
        shown(point, "lon"),
        shown(point, "lat")
    )];
    if let Some(closest) = items.first() {
        if let Some(distance) = closest.get("distance_m").filter(|d| !d.is_null()) {
            facts.push(format!(
                "Closest feature: '{}' at {} m.",
                display_name(closest),
                fixed_value(distance, 1)
            ));
        }
    }
    for item in rest(items, 5) {
        let name = display_name(item);
        facts.push(match item.get("distance_m").filter(|d| !d.is_null()) {
            Some(distance) => format!("Nearby feature '{name}' at {} m.", fixed_value(distance, 1)),
            None => format!("Nearby feature '{name}'."),
        });
    }
    facts
}

/// `value and float(value) > 0`, as the number to format.
fn positive(value: Option<&Value>) -> Option<f64> {
    value.filter(|v| truthy(v)).and_then(py_float).filter(|x| *x > 0.0)
}

fn facts_from_query_layer(data: &JsonMap) -> Vec<String> {
    let items = list_of(data, &["items", "features", "results"]);
    let mut facts = vec![format!(
        "spatial.query_layer returned {} features from layer '{}'.",
        py_str(&total_of(data, items)),
        text(data, "layer", "")
    )];
    for item in first(items, 5) {
        let fields = as_map(Some(item));
        let mut parts = vec![format!("Feature '{}'", display_name(item))];
        let geom_type = get_or(fields, &["geom_type", "geometry_type"]);
        if truthy(&geom_type) {
            parts.push(format!("type {}", py_str(&geom_type)));
        }
        if let (Some(lon), Some(lat)) = (get(fields, "lon"), get(fields, "lat")) {
            parts.push(format!("at ({}, {})", fixed_value(lon, 5), fixed_value(lat, 5)));
        }
        if let Some(length) = positive(fields.get("length_m")) {
            parts.push(format!("length {} m", fixed(length, 1)));
        }
        if let Some(area) = positive(fields.get("area_m2")) {
            parts.push(format!("area {} m²", fixed(area, 1)));
        }
        facts.push(format!("{}.", parts.join(", ")));
    }
    facts
}

/// `seg.get("name") or seg.get("segment_name") or seg.get("label")`, if any.
fn segment_name(segment: &Value) -> Option<Value> {
    Some(get_or(as_map(Some(segment)), &["name", "segment_name", "label"])).filter(truthy)
}

fn facts_from_network_trace(data: &JsonMap) -> Vec<String> {
    let segments = list_of(data, &["segments", "features"]);
    let flag = |key: &str| data.get(key).is_some_and(truthy);
    let path_found = flag("path_found") || flag("ok_path") || !segments.is_empty();

    let mut facts = vec![if path_found {
        "spatial.network_trace found a valid route.".to_string()
    } else {
        "spatial.network_trace did not find a valid route.".to_string()
    }];
    let reason = get_or(data, &["reason", "status_reason"]);
    if truthy(&reason) {
        facts.push(format!("Technical reason reported by spatial.network_trace: {}.", py_str(&reason)));
    }
    if let Some(node_count) = get(data, "node_count") {
        facts.push(format!("The network node count was {}.", py_str(node_count)));
    }
    let total_length = get_or(data, &["total_length_m", "length_m"]);
    if !total_length.is_null() {
        facts.push(format!("The estimated total route length is {} meters.", py_str(&total_length)));
    }
    let start_snap = get_or(data, &["start_snap_distance_m", "start_snap_m"]);
    if !start_snap.is_null() {
        facts.push(format!("The start snap distance was {} meters.", py_str(&start_snap)));
    }
    let end_snap = get_or(data, &["end_snap_distance_m", "end_snap_m"]);
    if !end_snap.is_null() {
        facts.push(format!("The end snap distance was {} meters.", py_str(&end_snap)));
    }
    if !segments.is_empty() {
        facts.push(format!("{} route segments were generated.", segments.len()));
    }
    for segment in first(segments, 10) {
        if let Some(name) = segment_name(segment) {
            facts.push(format!("Route segment detected: '{}'.", py_str(&name)));
        }
    }
    facts
}

/// `{k: group.get(k) for k in group_by if k in group}`.
fn group_key(group: &Value, group_by: &[Value]) -> JsonMap {
    let group = as_map(Some(group));
    group_by
        .iter()
        .filter_map(Value::as_str)
        .filter_map(|key| group.get(key).map(|value| (key.to_string(), value.clone())))
        .collect()
}

fn facts_from_aggregate(data: &JsonMap) -> Vec<String> {
    let group_by = as_list(data.get("group_by"));
    let groups = as_list(data.get("groups"));
    let aggs = as_list(data.get("aggs"));

    let group_by_text =
        if group_by.is_empty() { "?".to_string() } else { group_by.iter().map(py_str).collect::<Vec<_>>().join(", ") };
    let mut facts = vec![format!(
        "spatial.aggregate grouped layer '{}' by [{group_by_text}]: {} distinct groups.",
        text(data, "layer", ""),
        text(data, "total_groups", "0")
    )];
    if !aggs.is_empty() {
        let described: Vec<String> = aggs
            .iter()
            .map(|agg| format!("{}({})", py_str_opt(agg.get("func")), py_str_opt(agg.get("field"))))
            .collect();
        facts.push(format!("Aggregations computed: {}.", described.join(", ")));
    }
    if let Some(top) = groups.first() {
        facts.push(format!(
            "Dominant group: {} with {} features.",
            py_repr(&Value::Object(group_key(top, group_by))),
            py_str_opt(top.get("count"))
        ));
    }
    for group in rest(groups, 5) {
        facts.push(format!(
            "Group {}: {} features.",
            py_repr(&Value::Object(group_key(group, group_by))),
            py_str_opt(group.get("count"))
        ));
    }
    facts
}

fn facts_from_buffer(data: &JsonMap) -> Vec<String> {
    let source = as_map(data.get("source"));
    let items = as_list(data.get("items"));
    let source_text = if source.get("type").and_then(Value::as_str) == Some("point") {
        format!("point ({}, {})", shown(source, "lon"), shown(source, "lat"))
    } else {
        format!("feature {} of layer '{}'", shown(source, "id"), shown(source, "layer"))
    };

    let mut facts = vec![format!(
        "spatial.buffer found {} features of '{}' within a {} m radius around {source_text}.",
        text(data, "count_total", "0"),
        text(data, "target_layer", ""),
        shown(data, "buffer_m")
    )];
    if let Some(closest) = items.first() {
        if let Some(distance) = closest.get("distance_m").filter(|d| !d.is_null()) {
            facts.push(format!(
                "Closest feature to the buffer: '{}' at {} m.",
                display_name(closest),
                fixed_value(distance, 1)
            ));
        }
    }
    for item in rest(items, 5) {
        let name = display_name(item);
        facts.push(match item.get("distance_m").filter(|d| !d.is_null()) {
            Some(distance) => format!("Feature '{name}' at {} m.", fixed_value(distance, 1)),
            None => format!("Feature '{name}' within the buffer."),
        });
    }
    facts
}

fn facts_from_route_cost(data: &JsonMap) -> Vec<String> {
    let layer = text(data, "layer", "");
    let mut facts = Vec::new();
    if data.get("path_found").is_some_and(truthy) {
        facts.push(format!(
            "spatial.route_cost found a route in layer '{layer}' (metric: {}).",
            text(data, "metric", "cost")
        ));
        if let Some(total_cost) = get(data, "total_cost") {
            facts.push(format!("Total route cost: {}.", fixed_value(total_cost, 4)));
        }
        if let Some(total_length) = get(data, "total_length_m") {
            facts.push(format!("Total route length: {} m.", fixed_value(total_length, 1)));
        }
        let segment_ids = as_list(data.get("segment_ids"));
        if !segment_ids.is_empty() {
            facts.push(format!(
                "The route traverses {} segments (IDs: {}).",
                segment_ids.len(),
                py_repr(&Value::Array(first(segment_ids, 10).to_vec()))
            ));
        }
        if let Some(snap) = get(data, "start_snap_m") {
            facts.push(format!("Start snap distance: {} m.", fixed_value(snap, 1)));
        }
        if let Some(snap) = get(data, "end_snap_m") {
            facts.push(format!("End snap distance: {} m.", fixed_value(snap, 1)));
        }
    } else {
        facts.push(format!("spatial.route_cost found no route in layer '{layer}'."));
        if let Some(reason) = data.get("reason").filter(|r| truthy(r)) {
            facts.push(format!("Reason: {}.", py_str(reason)));
        }
    }
    facts
}

fn facts_from_dissolve(data: &JsonMap) -> Vec<String> {
    let dissolve_field = text(data, "dissolve_field", "");
    let mut facts = vec![format!(
        "spatial.dissolve merged layer '{}' by field '{dissolve_field}': {} resulting groups.",
        text(data, "layer", ""),
        text(data, "total_groups", "0")
    )];
    for feature in first(as_list(data.get("dissolved_features")), 5) {
        let feature = as_map(Some(feature));
        let value = text(feature, &dissolve_field, "?");
        let count = text(feature, "feature_count", "?");
        facts.push(match get(feature, "dissolved_area_m2") {
            Some(area) => {
                format!("Group '{value}': {count} original features, merged area {} m².", fixed_value(area, 1))
            }
            None => format!("Group '{value}': {count} original features."),
        });
    }
    facts
}

/// `item.get("id") or item.get("fid")`.
fn feature_id(item: &Value) -> String {
    py_str(&get_or(as_map(Some(item)), &["id", "fid"]))
}

fn facts_from_centroid(data: &JsonMap) -> Vec<String> {
    let mut facts = vec![format!(
        "spatial.centroid extracted {} centroids from layer '{}'.",
        text(data, "count_total", "0"),
        text(data, "layer", "")
    )];
    for item in first(as_list(data.get("items")), 5) {
        let fields = as_map(Some(item));
        if let (Some(lon), Some(lat)) = (get(fields, "centroid_lon"), get(fields, "centroid_lat")) {
            facts.push(format!(
                "Centroid of feature {}: ({}, {}).",
                feature_id(item),
                fixed_value(lon, 5),
                fixed_value(lat, 5)
            ));
        }
    }
    facts
}

fn facts_from_count_within(data: &JsonMap) -> Vec<String> {
    let target = text(data, "target_layer", "");
    let mut facts = vec![format!(
        "spatial.count_within: count of '{target}' within each feature of '{}'.",
        text(data, "source_layer", "")
    )];
    for item in first(as_list(data.get("items")), 5) {
        facts.push(format!(
            "Feature {}: {} features of '{target}' inside it.",
            feature_id(item),
            text(as_map(Some(item)), "count_within", "0")
        ));
    }
    facts
}

fn facts_from_spatial_join(data: &JsonMap) -> Vec<String> {
    let count = get_default(data, "count_total", json!(as_list(data.get("items")).len()));
    vec![format!(
        "spatial.spatial_join ({}): attached attributes from '{}' to {} features of '{}'.",
        text(data, "join_type", ""),
        text(data, "join_layer", ""),
        py_str(&count),
        text(data, "source_layer", "")
    )]
}

fn facts_from_clip(data: &JsonMap) -> Vec<String> {
    let clip_layer = data.get("clip_layer").filter(|v| truthy(v)).map(py_str).unwrap_or_else(|| "bbox".into());
    let items = as_list(data.get("items"));
    let mut facts = vec![format!(
        "spatial.clip clipped {} features of '{}' to the geometry of '{clip_layer}'.",
        items.len(),
        text(data, "source_layer", "")
    )];
    for item in first(items, 3) {
        let fields = as_map(Some(item));
        if let Some(area) = positive(fields.get("clipped_area_m2")) {
            facts.push(format!("Feature {}: clipped area {} m².", feature_id(item), fixed(area, 1)));
        } else if let Some(length) = positive(fields.get("clipped_length_m")) {
            facts.push(format!("Feature {}: clipped length {} m.", feature_id(item), fixed(length, 1)));
        }
    }
    facts
}

fn facts_from_difference(data: &JsonMap) -> Vec<String> {
    let source = text(data, "source_layer", "");
    let subtract = text(data, "subtract_layer", "");
    vec![match (get(data, "original_area_m2"), get(data, "difference_area_m2")) {
        (Some(original), Some(difference)) => format!(
            "spatial.difference: original area of '{source}' {} m², remaining area after subtracting \
             '{subtract}': {} m² ({} features subtracted).",
            fixed_value(original, 1),
            fixed_value(difference, 1),
            text(data, "subtracted_features", "0")
        ),
        _ => format!("spatial.difference run on '{source}' subtracting '{subtract}'."),
    }]
}

fn facts_from_grid_stats(data: &JsonMap) -> Vec<String> {
    let cells = as_list(data.get("cells"));
    let non_empty = get_default(data, "non_empty_cells", json!(cells.len()));
    let mut facts = vec![format!(
        "spatial.grid_stats: {} cells containing features of '{}' (resolution {} m).",
        py_str(&non_empty),
        text(data, "layer", ""),
        shown(data, "cell_size_m")
    )];
    if let Some(top) = cells.first() {
        let top = as_map(Some(top));
        facts.push(format!(
            "Densest cell: col={}, row={}, count={}.",
            shown(top, "col"),
            shown(top, "row"),
            shown(top, "count")
        ));
    }
    facts
}

fn facts_from_cluster_dbscan(data: &JsonMap) -> Vec<String> {
    let mut facts = vec![format!(
        "spatial.cluster_dbscan on '{}' (eps={} m, min_points={}): {} clusters found, {} outliers out of {} total \
         features.",
        text(data, "layer", ""),
        shown(data, "eps_m"),
        shown(data, "min_points"),
        text(data, "cluster_count", "0"),
        text(data, "noise_count", "0"),
        text(data, "total_features", "0")
    )];
    let is_noise = |cluster: &&Value| cluster.get("cluster_id").and_then(as_number) == Some(-1.0);
    if let Some(top) = as_list(data.get("cluster_summary")).iter().find(|cluster| !is_noise(cluster)) {
        let top = as_map(Some(top));
        let coordinate = |key: &str| fixed_value(&get_default(top, key, json!(0)), 5);
        facts.push(format!(
            "Largest cluster: id={}, {} features, centroid ({}, {}).",
            shown(top, "cluster_id"),
            shown(top, "count"),
            coordinate("centroid_lon"),
            coordinate("centroid_lat")
        ));
    }
    facts
}

fn facts_from_convex_hull(data: &JsonMap) -> Vec<String> {
    let area = data.get("hull_area_m2").filter(|v| truthy(v));
    let lon = data.get("centroid_lon").filter(|v| truthy(v));
    let lat = data.get("centroid_lat").filter(|v| truthy(v));
    let area_text = area.map(|a| format!(", area={} m²", thousands_value(a, 0))).unwrap_or_default();
    let coord_text = match (lon, lat) {
        (Some(lon), Some(lat)) => format!(", centroid ({}, {})", fixed_value(lon, 5), fixed_value(lat, 5)),
        _ => String::new(),
    };
    vec![format!(
        "spatial.convex_hull of '{}': {} features included{area_text}{coord_text}.",
        text(data, "layer", ""),
        text(data, "feature_count", "0")
    )]
}

fn facts_from_voronoi(data: &JsonMap) -> Vec<String> {
    let mut facts = vec![format!(
        "spatial.voronoi of '{}': {} Voronoi polygons generated.",
        text(data, "layer", ""),
        text(data, "polygon_count", "0")
    )];
    let areas: Vec<f64> = as_list(data.get("polygons"))
        .iter()
        .filter_map(|polygon| polygon.get("voronoi_area_m2").filter(|v| truthy(v)).and_then(as_number))
        .collect();
    if !areas.is_empty() {
        let min = areas.iter().copied().fold(f64::INFINITY, f64::min);
        let max = areas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        facts.push(format!(
            "Mean area of influence: {} m² (range {}–{} m²).",
            thousands(py_sum(&areas) / areas.len() as f64, 0),
            thousands(min, 0),
            thousands(max, 0)
        ));
    }
    facts
}

fn facts_from_measure(data: &JsonMap) -> Vec<String> {
    let layer = text(data, "layer", "");
    let geometry_type = data.get("geometry_type").and_then(Value::as_str).unwrap_or("");
    let mut facts = Vec::new();

    if let Some(group_by) = data.get("group_by").filter(|v| truthy(v)) {
        let groups = as_list(data.get("groups"));
        facts.push(format!(
            "spatial.measure of '{layer}' grouped by '{}': {} groups.",
            py_str(group_by),
            groups.len()
        ));
        for group in first(groups, 3) {
            let group = as_map(Some(group));
            let value = |key: &str| group.get(key).filter(|v| truthy(v));
            let metric = match geometry_type {
                "line" => value("total_length_m").map(|v| format!("length={} m", thousands_value(v, 0))),
                "polygon" => value("total_area_m2").map(|v| format!("area={} m²", thousands_value(v, 0))),
                _ => value("feature_count").map(|v| format!("count={}", py_str(v))),
            };
            let label = group_by.as_str().and_then(|key| group.get(key)).map(py_str).unwrap_or_else(|| "?".into());
            facts.push(format!("  {label}: {}", metric.unwrap_or_default()));
        }
        return facts;
    }

    let totals = as_map(data.get("totals"));
    facts.push(match geometry_type {
        "line" => match totals.get("total_length_m").filter(|v| truthy(v)) {
            Some(total) => format!(
                "spatial.measure of '{layer}' (lines): total length={} m, mean={} m/feature.",
                thousands_value(total, 0),
                thousands_value(totals.get("avg_length_m").unwrap_or(&Value::Null), 0)
            ),
            None => format!("spatial.measure of '{layer}': no length data."),
        },
        "polygon" => match totals.get("total_area_m2").filter(|v| truthy(v)) {
            Some(total) => {
                format!("spatial.measure of '{layer}' (polygons): total area={} m².", thousands_value(total, 0))
            }
            None => format!("spatial.measure of '{layer}': no area data."),
        },
        _ => format!("spatial.measure of '{layer}': {} points.", text(totals, "feature_count", "0")),
    });
    facts
}

fn facts_from_overlay(data: &JsonMap) -> Vec<String> {
    let (layer_a, layer_b) = (text(data, "layer_a", ""), text(data, "layer_b", ""));
    let mode = text(data, "mode", "");
    vec![if data.get("is_empty").is_some_and(truthy) {
        format!("spatial.overlay ({mode}) between '{layer_a}' and '{layer_b}': empty result (no overlap).")
    } else {
        format!(
            "spatial.overlay ({mode}) between '{layer_a}' and '{layer_b}': result area={} m².",
            thousands_value(&get_default(data, "result_area_m2", json!(0)), 0)
        )
    }]
}

fn facts_from_nearest_neighbor(data: &JsonMap) -> Vec<String> {
    let max_text = data
        .get("max_distance_m")
        .filter(|v| truthy(v))
        .map(|max| format!(" (max {} m)", py_str(max)))
        .unwrap_or_default();
    let mut facts = vec![format!(
        "spatial.nearest_neighbor '{}' → '{}'{max_text}: {} pairs found.",
        text(data, "source_layer", ""),
        text(data, "neighbor_layer", ""),
        text(data, "pair_count", "0")
    )];
    // `p.get("distance_m", 0)` for the pairs whose distance is not None.
    let distances: Vec<f64> = as_list(data.get("pairs"))
        .iter()
        .filter_map(|pair| pair.get("distance_m").filter(|d| !d.is_null()).and_then(as_number))
        .collect();
    if !distances.is_empty() {
        let min = distances.iter().copied().fold(f64::INFINITY, f64::min);
        let max = distances.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        facts.push(format!(
            "Mean distance to neighbor: {} m (min {} m, max {} m).",
            thousands(py_sum(&distances) / distances.len() as f64, 1),
            thousands(min, 1),
            thousands(max, 1)
        ));
    }
    facts
}

fn facts_from_within_distance(data: &JsonMap) -> Vec<String> {
    vec![format!(
        "spatial.within_distance: {} features of '{}' within {} m of '{}'.",
        text(data, "total_within_distance", "0"),
        text(data, "source_layer", ""),
        text(data, "distance_m", "0"),
        text(data, "reference_layer", "")
    )]
}

fn facts_from_topology_check(data: &JsonMap) -> Vec<String> {
    let layer = text(data, "layer", "");
    let total = text(data, "total_features_checked", "0");
    if data.get("is_topologically_clean").is_some_and(truthy) {
        return vec![format!("spatial.topology_check of '{layer}': {total} features checked, no issues detected.")];
    }
    let mut facts = vec![format!(
        "spatial.topology_check of '{layer}': {total} features checked, {} invalid/empty geometries found.",
        text(data, "invalid_geometry_count", "0")
    )];
    if let Some(pairs) = get(data, "overlapping_pairs_count").filter(|p| as_number(p).is_some_and(|n| n > 0.0)) {
        facts.push(format!("Additionally, {} overlapping pairs detected.", py_str(pairs)));
    }
    facts
}

// ── Structured facts ───────────────────────────────────────────────────────

/// `data.get(key)` as a JSON value (null when missing).
fn field(data: &JsonMap, key: &str) -> Value {
    data.get(key).cloned().unwrap_or(Value::Null)
}

fn extract_dissolve_facts(data: &JsonMap, max_items: usize) -> Value {
    let features = as_list(data.get("dissolved_features"));
    let total = get_default(data, "total_groups", json!(features.len()));
    listing(
        json!({
            "tool": "spatial.dissolve",
            "layer": field(data, "layer"),
            "dissolve_field": field(data, "dissolve_field"),
            "total_groups": total,
        }),
        "groups",
        features,
        Some(&total),
        max_items,
    )
}

fn extract_centroid_facts(data: &JsonMap, max_items: usize) -> Value {
    let items = as_list(data.get("items"));
    let total = get_default(data, "count_total", json!(items.len()));
    listing(
        json!({"tool": "spatial.centroid", "layer": field(data, "layer"), "count_total": total}),
        "items",
        items,
        Some(&total),
        max_items,
    )
}

fn extract_count_within_facts(data: &JsonMap, max_items: usize) -> Value {
    listing(
        json!({
            "tool": "spatial.count_within",
            "source_layer": field(data, "source_layer"),
            "target_layer": field(data, "target_layer"),
        }),
        "items",
        as_list(data.get("items")),
        data.get("count_total"),
        max_items,
    )
}

fn extract_spatial_join_facts(data: &JsonMap, max_items: usize) -> Value {
    listing(
        json!({
            "tool": "spatial.spatial_join",
            "source_layer": field(data, "source_layer"),
            "join_layer": field(data, "join_layer"),
            "join_type": field(data, "join_type"),
            "count_total": field(data, "count_total"),
        }),
        "items",
        as_list(data.get("items")),
        data.get("count_total"),
        max_items,
    )
}

fn extract_clip_facts(data: &JsonMap, max_items: usize) -> Value {
    listing(
        json!({
            "tool": "spatial.clip",
            "source_layer": field(data, "source_layer"),
            "clip_layer": field(data, "clip_layer"),
            "count_total": field(data, "count_total"),
        }),
        "items",
        as_list(data.get("items")),
        data.get("count_total"),
        max_items,
    )
}

fn extract_difference_facts(data: &JsonMap, _max_items: usize) -> Value {
    json!({
        "tool": "spatial.difference",
        "source_layer": field(data, "source_layer"),
        "subtract_layer": field(data, "subtract_layer"),
        "original_area_m2": field(data, "original_area_m2"),
        "difference_area_m2": field(data, "difference_area_m2"),
        "subtracted_features": field(data, "subtracted_features"),
    })
}

fn extract_grid_stats_facts(data: &JsonMap, max_items: usize) -> Value {
    let cells = as_list(data.get("cells"));
    let non_empty = get_default(data, "non_empty_cells", json!(cells.len()));
    listing(
        json!({
            "tool": "spatial.grid_stats",
            "layer": field(data, "layer"),
            "cell_size_m": field(data, "cell_size_m"),
            "non_empty_cells": non_empty,
        }),
        "top_cells",
        cells,
        Some(&non_empty),
        max_items,
    )
}

fn extract_cluster_dbscan_facts(data: &JsonMap, _max_items: usize) -> Value {
    json!({
        "tool": "spatial.cluster_dbscan",
        "layer": field(data, "layer"),
        "eps_m": field(data, "eps_m"),
        "min_points": field(data, "min_points"),
        "cluster_count": field(data, "cluster_count"),
        "noise_count": field(data, "noise_count"),
        "total_features": field(data, "total_features"),
        "cluster_summary": as_list(data.get("cluster_summary")),
    })
}

fn extract_convex_hull_facts(data: &JsonMap, _max_items: usize) -> Value {
    json!({
        "tool": "spatial.convex_hull",
        "layer": field(data, "layer"),
        "feature_count": field(data, "feature_count"),
        "hull_area_m2": field(data, "hull_area_m2"),
        "centroid_lon": field(data, "centroid_lon"),
        "centroid_lat": field(data, "centroid_lat"),
    })
}

fn extract_voronoi_facts(data: &JsonMap, max_items: usize) -> Value {
    listing(
        json!({
            "tool": "spatial.voronoi",
            "layer": field(data, "layer"),
            "polygon_count": field(data, "polygon_count"),
        }),
        "polygons",
        as_list(data.get("polygons")),
        data.get("polygon_count"),
        max_items,
    )
}

fn extract_measure_facts(data: &JsonMap, max_items: usize) -> Value {
    listing(
        json!({
            "tool": "spatial.measure",
            "layer": field(data, "layer"),
            "geometry_type": field(data, "geometry_type"),
            "group_by": field(data, "group_by"),
            "totals": field(data, "totals"),
        }),
        "groups",
        as_list(data.get("groups")),
        None,
        max_items,
    )
}

fn extract_overlay_facts(data: &JsonMap, _max_items: usize) -> Value {
    json!({
        "tool": "spatial.overlay",
        "layer_a": field(data, "layer_a"),
        "layer_b": field(data, "layer_b"),
        "mode": field(data, "mode"),
        "result_area_m2": field(data, "result_area_m2"),
        "is_empty": field(data, "is_empty"),
    })
}

fn extract_nearest_neighbor_facts(data: &JsonMap, max_items: usize) -> Value {
    listing(
        json!({
            "tool": "spatial.nearest_neighbor",
            "source_layer": field(data, "source_layer"),
            "neighbor_layer": field(data, "neighbor_layer"),
            "max_distance_m": field(data, "max_distance_m"),
            "pair_count": field(data, "pair_count"),
        }),
        "pairs",
        as_list(data.get("pairs")),
        data.get("pair_count"),
        max_items,
    )
}

fn extract_within_distance_facts(data: &JsonMap, max_items: usize) -> Value {
    listing(
        json!({
            "tool": "spatial.within_distance",
            "source_layer": field(data, "source_layer"),
            "reference_layer": field(data, "reference_layer"),
            "distance_m": field(data, "distance_m"),
            "total_within_distance": field(data, "total_within_distance"),
        }),
        "features",
        as_list(data.get("features")),
        data.get("total_within_distance"),
        max_items,
    )
}

fn extract_topology_check_facts(data: &JsonMap, max_items: usize) -> Value {
    listing(
        json!({
            "tool": "spatial.topology_check",
            "layer": field(data, "layer"),
            "total_features_checked": field(data, "total_features_checked"),
            "invalid_geometry_count": field(data, "invalid_geometry_count"),
            "is_topologically_clean": field(data, "is_topologically_clean"),
            "overlapping_pairs_count": field(data, "overlapping_pairs_count"),
        }),
        "invalid_features",
        as_list(data.get("invalid_features")),
        data.get("invalid_geometry_count"),
        max_items,
    )
}

fn extract_intersects_facts(data: &JsonMap, max_items: usize) -> Value {
    let features = list_of(data, &["features", "items", "results"]);
    let total = total_of(data, features);
    let pairs: Vec<Value> = first(features, max_items)
        .iter()
        .map(|feature| {
            let (source, target, geom_type) = intersection_parts(feature);
            json!({"source": source, "target": target, "intersection_geom_type": geom_type})
        })
        .collect();
    listing(
        json!({
            "tool": "spatial.intersects",
            "total_matches": total,
            "source_layer": field(data, "source_layer"),
            "target_layer": field(data, "target_layer"),
            "supports_intersection": true,
            "supports_containment": false,
        }),
        "pairs",
        &pairs,
        Some(&total),
        max_items,
    )
}

fn extract_query_layer_facts(data: &JsonMap, max_items: usize) -> Value {
    let items = list_of(data, &["items", "features", "results"]);
    let total = total_of(data, items);
    listing(
        json!({"tool": "spatial.query_layer", "layer": field(data, "layer"), "total_features": total}),
        "items",
        items,
        Some(&total),
        max_items,
    )
}

/// `{"name": f.get("name") or str(f.get("id", "")), "distance_m": ...}` of the first item.
fn closest_of(items: &[Value]) -> Value {
    let Some(closest) = items.first() else { return Value::Null };
    let fields = as_map(Some(closest));
    let name = match fields.get("name").filter(|name| truthy(name)) {
        Some(name) => name.clone(),
        None => Value::String(text(fields, "id", "")),
    };
    json!({"name": name, "distance_m": field(fields, "distance_m")})
}

fn extract_nearby_facts(data: &JsonMap, max_items: usize) -> Value {
    let items = list_of(data, &["items", "features", "results"]);
    let total = total_of(data, items);
    listing(
        json!({
            "tool": "spatial.nearby",
            "layer": field(data, "layer"),
            "radius_m": field(data, "radius_m"),
            "point": field(data, "point"),
            "total_features": total,
            "closest": closest_of(items),
        }),
        "items",
        items,
        Some(&total),
        max_items,
    )
}

/// `a + b` of two numbers, an integer while both are.
fn add(a: &Value, b: &Value) -> Value {
    match (a.as_i64(), b.as_i64()) {
        (Some(x), Some(y)) => json!(x + y),
        _ => geoagents_common::util::num(as_number(a).unwrap_or(0.0) + as_number(b).unwrap_or(0.0)),
    }
}

/// `layer.get("count") or layer.get("feature_count") or 0`.
fn layer_count(layer: &JsonMap) -> Value {
    Some(get_or(layer, &["count", "feature_count"])).filter(truthy).unwrap_or(json!(0))
}

fn extract_context_pack_facts(data: &JsonMap, _max_items: usize) -> Value {
    let executive = as_map(data.get("executive_summary"));
    let layers = list_of(data, &["layers", "layer_summaries"]);

    let mut total_features = get(executive, "total_features_detected").cloned().unwrap_or(json!(0));
    if !truthy(&total_features) {
        for layer in layers {
            total_features = add(&total_features, &layer_count(as_map(Some(layer))));
        }
    }
    let normalized_layers: Vec<Value> = first(layers, 20)
        .iter()
        .map(|layer| {
            let layer = as_map(Some(layer));
            json!({
                "name": field(layer, "name"),
                "count": layer_count(layer),
                "geometry_type": get_or(layer, &["geometry_type", "dominant_geometry_type"]),
                "sample_names": as_list(layer.get("sample_names")),
            })
        })
        .collect();

    json!({
        "tool": "spatial.context_pack",
        "total_layers": get_default(executive, "total_layers_consulted", json!(layers.len())),
        "non_empty_layers": field(executive, "non_empty_layers"),
        "total_features": total_features,
        "layers": normalized_layers,
        "highlights": first(as_list(data.get("highlights")), 10),
    })
}

fn extract_network_trace_facts(data: &JsonMap, _max_items: usize) -> Value {
    let segments = list_of(data, &["segments", "features"]);
    let flag = |key: &str| data.get(key).is_some_and(truthy);
    let segment_names: Vec<Value> = first(segments, 20).iter().filter_map(segment_name).collect();
    json!({
        "tool": "spatial.network_trace",
        "path_found": flag("path_found") || flag("ok_path") || !segments.is_empty(),
        "reason": get_or(data, &["reason", "status_reason"]),
        "node_count": field(data, "node_count"),
        "total_segments": segments.len(),
        "total_length_m": get_or(data, &["total_length_m", "length_m"]),
        "start_snap_distance_m": get_or(data, &["start_snap_distance_m", "start_snap_m"]),
        "end_snap_distance_m": get_or(data, &["end_snap_distance_m", "end_snap_m"]),
        "segment_names": segment_names,
    })
}

fn extract_aggregate_facts(data: &JsonMap, max_items: usize) -> Value {
    let groups = as_list(data.get("groups"));
    let group_by = as_list(data.get("group_by"));
    let aggs = as_list(data.get("aggs"));

    let top_group = match groups.first() {
        Some(group) => {
            let fields = as_map(Some(group));
            let mut top = group_key(group, group_by);
            top.insert("count".into(), field(fields, "count"));
            for agg in aggs {
                let alias = match agg.get("alias").filter(|alias| truthy(alias)) {
                    Some(alias) => py_str(alias),
                    None => format!("{}_{}", py_str_opt(agg.get("func")), py_str_opt(agg.get("field"))),
                };
                if let Some(value) = fields.get(&alias) {
                    top.insert(alias, value.clone());
                }
            }
            Value::Object(top)
        }
        None => Value::Null,
    };

    let total = get_default(data, "total_groups", json!(groups.len()));
    let aggs: Vec<Value> = aggs
        .iter()
        .map(|agg| {
            json!({
                "func": agg.get("func").cloned().unwrap_or(Value::Null),
                "field": agg.get("field").cloned().unwrap_or(Value::Null),
            })
        })
        .collect();
    listing(
        json!({
            "tool": "spatial.aggregate",
            "layer": field(data, "layer"),
            "group_by": group_by,
            "aggs": aggs,
            "total_groups": total,
            "top_group": top_group,
        }),
        "groups",
        groups,
        Some(&total),
        max_items,
    )
}

fn extract_buffer_facts(data: &JsonMap, max_items: usize) -> Value {
    let items = as_list(data.get("items"));
    let total = get_default(data, "count_total", json!(0));
    listing(
        json!({
            "tool": "spatial.buffer",
            "target_layer": field(data, "target_layer"),
            "buffer_m": field(data, "buffer_m"),
            "source": Value::Object(as_map(data.get("source")).clone()),
            "count_total": total,
            "closest": closest_of(items),
        }),
        "items",
        items,
        Some(&total),
        max_items,
    )
}

fn extract_route_cost_facts(data: &JsonMap, _max_items: usize) -> Value {
    json!({
        "tool": "spatial.route_cost",
        "layer": field(data, "layer"),
        "metric": field(data, "metric"),
        "path_found": data.get("path_found").is_some_and(truthy),
        "reason": field(data, "reason"),
        "total_cost": field(data, "total_cost"),
        "total_length_m": field(data, "total_length_m"),
        "segment_count": as_list(data.get("segment_ids")).len(),
        "start_snap_m": field(data, "start_snap_m"),
        "end_snap_m": field(data, "end_snap_m"),
    })
}

type StructuredExtractor = fn(&JsonMap, usize) -> Value;
type TextBuilder = fn(&JsonMap) -> Vec<String>;

fn structured_extractor(tool: &str) -> Option<StructuredExtractor> {
    Some(match tool {
        "spatial.intersects" => extract_intersects_facts,
        "spatial.query_layer" => extract_query_layer_facts,
        "spatial.nearby" => extract_nearby_facts,
        "spatial.context_pack" => extract_context_pack_facts,
        "spatial.network_trace" => extract_network_trace_facts,
        "spatial.aggregate" => extract_aggregate_facts,
        "spatial.buffer" => extract_buffer_facts,
        "spatial.route_cost" => extract_route_cost_facts,
        "spatial.dissolve" => extract_dissolve_facts,
        "spatial.centroid" => extract_centroid_facts,
        "spatial.count_within" => extract_count_within_facts,
        "spatial.spatial_join" => extract_spatial_join_facts,
        "spatial.clip" => extract_clip_facts,
        "spatial.difference" => extract_difference_facts,
        "spatial.grid_stats" => extract_grid_stats_facts,
        "spatial.cluster_dbscan" => extract_cluster_dbscan_facts,
        "spatial.convex_hull" => extract_convex_hull_facts,
        "spatial.voronoi" => extract_voronoi_facts,
        "spatial.measure" => extract_measure_facts,
        "spatial.overlay" => extract_overlay_facts,
        "spatial.nearest_neighbor" => extract_nearest_neighbor_facts,
        "spatial.within_distance" => extract_within_distance_facts,
        "spatial.topology_check" => extract_topology_check_facts,
        _ => return None,
    })
}

fn text_builder(tool: &str) -> Option<TextBuilder> {
    Some(match tool {
        "spatial.summary" => facts_from_spatial_summary,
        "spatial.context_pack" => facts_from_context_pack,
        "spatial.intersects" => facts_from_intersects,
        "spatial.nearby" => facts_from_nearby,
        "spatial.query_layer" => facts_from_query_layer,
        "spatial.network_trace" => facts_from_network_trace,
        "spatial.aggregate" => facts_from_aggregate,
        "spatial.buffer" => facts_from_buffer,
        "spatial.route_cost" => facts_from_route_cost,
        "spatial.dissolve" => facts_from_dissolve,
        "spatial.centroid" => facts_from_centroid,
        "spatial.count_within" => facts_from_count_within,
        "spatial.spatial_join" => facts_from_spatial_join,
        "spatial.clip" => facts_from_clip,
        "spatial.difference" => facts_from_difference,
        "spatial.grid_stats" => facts_from_grid_stats,
        "spatial.cluster_dbscan" => facts_from_cluster_dbscan,
        "spatial.convex_hull" => facts_from_convex_hull,
        "spatial.voronoi" => facts_from_voronoi,
        "spatial.measure" => facts_from_measure,
        "spatial.overlay" => facts_from_overlay,
        "spatial.nearest_neighbor" => facts_from_nearest_neighbor,
        "spatial.within_distance" => facts_from_within_distance,
        "spatial.topology_check" => facts_from_topology_check,
        _ => return None,
    })
}

fn is_tool_step(step: &Value) -> bool {
    step.get("type").and_then(Value::as_str) == Some("tool")
}

/// Structured facts of the tool steps that succeeded, with lists of up to
/// `max_items` elements.
pub fn extract_structured_facts_with(step_outputs: &[Value], max_items: usize) -> Vec<Value> {
    let max_items = max_items.max(1);
    step_outputs
        .iter()
        .filter(|step| is_tool_step(step) && step.get("ok").is_some_and(truthy))
        .filter_map(|step| {
            let extractor = structured_extractor(step.get("name").and_then(Value::as_str).unwrap_or(""))?;
            Some(extractor(data_of(step), max_items))
        })
        .collect()
}

/// Structured facts of the tool steps that succeeded. The size of the lists
/// is AGENTS_SYNTHESIZER_MAX_ITEMS, read from the environment.
pub fn extract_structured_facts(step_outputs: &[Value]) -> Vec<Value> {
    extract_structured_facts_with(step_outputs, env_max_items())
}

/// One sentence per finding of each tool step (or its error), as JSON strings.
pub fn build_tool_facts(step_outputs: &[Value]) -> Vec<Value> {
    let mut facts: Vec<String> = Vec::new();
    for step in step_outputs.iter().filter(|step| is_tool_step(step)) {
        let tool_name = step.get("name").map(py_str).unwrap_or_default();
        if !step.get("ok").is_some_and(truthy) {
            let error = step.get("error").map(py_str).unwrap_or_default();
            facts.push(format!("Tool '{tool_name}' failed with error: {error}"));
            continue;
        }
        match text_builder(&tool_name) {
            Some(builder) => facts.extend(builder(data_of(step))),
            None => facts.push(format!("Tool '{tool_name}' ran successfully.")),
        }
    }
    facts.into_iter().map(Value::String).collect()
}

/// Verification of the hypotheses of the steps, grouped by status:
/// `{verified, refuted, inconclusive, not_evaluated, counts}`.
pub fn build_verification_summary(step_outputs: &[Value]) -> Value {
    const STATUSES: [&str; 4] = ["verified", "refuted", "inconclusive", "not_evaluated"];
    let mut groups: [Vec<Value>; 4] = Default::default();

    for step in step_outputs.iter().filter(|step| is_tool_step(step)) {
        let step = as_map(Some(step));
        let verification = as_map(step.get("verification"));
        let either = |a: &str, b: &str| first_truthy(&[verification.get(a), step.get(b)]).cloned().unwrap_or(Value::Null);
        let criteria = Some(either("criteria", "success_criteria")).filter(truthy).unwrap_or(json!({}));
        let item = json!({
            "id": field(step, "id"),
            "tool": field(step, "name"),
            "hypothesis": either("hypothesis", "hypothesis"),
            "target": either("target", "verification_target"),
            "reason": field(verification, "reason"),
            "observed": field(verification, "observed"),
            "criteria": criteria,
            "ok": field(step, "ok"),
            "error": field(step, "error"),
        });
        let status = verification.get("status").and_then(Value::as_str).unwrap_or("");
        let index = STATUSES.iter().position(|known| *known == status).unwrap_or(3);
        groups[index].push(item);
    }

    let mut summary = JsonMap::new();
    let mut counts = JsonMap::new();
    for (status, items) in STATUSES.iter().zip(groups) {
        counts.insert(status.to_string(), json!(items.len()));
        summary.insert(status.to_string(), Value::Array(items));
    }
    summary.insert("counts".into(), Value::Object(counts));
    Value::Object(summary)
}

pub struct SynthesisInput<'a> {
    pub goal: &'a str,
    pub agent_name: &'a str,
    pub agent_profile: &'a str,
    pub plan: &'a Value,
    pub step_outputs: &'a [Value],
    pub session_context: Option<&'a [Value]>,
    pub language: &'a str,
}

/// User prompt of the synthesizer: compact JSON with the goal, the facts and
/// the verification summary. `default_language` is AGENTS_RESPONSE_LANGUAGE
/// and `max_items` AGENTS_SYNTHESIZER_MAX_ITEMS.
pub fn build_synthesizer_user_prompt(input: &SynthesisInput<'_>, default_language: &str, max_items: usize) -> String {
    let executed_tool_names: Vec<Value> = input
        .step_outputs
        .iter()
        .filter(|step| is_tool_step(step))
        .map(|step| step.get("name").cloned().unwrap_or(Value::Null))
        .collect();

    // Compact summary of the plan (type and tool name only), to save tokens.
    let plan_tools: Vec<Value> = as_list(input.plan.get("steps"))
        .iter()
        .filter(|step| is_tool_step(step))
        .map(|step| json!({"type": "tool", "tool": get_or(as_map(Some(step)), &["tool", "name"])}))
        .collect();

    let mut payload = json!({
        "answer_language": answer_language(input.language, default_language),
        "goal": input.goal,
        "agent_name": input.agent_name,
        "agent_profile": input.agent_profile,
        "executed_tool_names": executed_tool_names,
        "plan_tools": plan_tools,
        "tool_facts": build_tool_facts(input.step_outputs),
        "structured_facts": extract_structured_facts_with(input.step_outputs, max_items),
        "verification_summary": build_verification_summary(input.step_outputs),
    });

    // Only the successful turns with a final text: the synthesizer does not need the failures.
    let previous: Vec<Value> = input
        .session_context
        .unwrap_or(&[])
        .iter()
        .filter(|turn| ["ok", "final_text"].iter().all(|key| turn.get(*key).is_some_and(truthy)))
        .map(|turn| json!({"goal": field(as_map(Some(turn)), "goal"), "final_text": field(as_map(Some(turn)), "final_text")}))
        .collect();
    if !previous.is_empty() {
        payload["session_context"] = Value::Array(previous);
    }
    dumps_compact(&payload)
}

/// Returns `{"final_text": "..."}`. What is highlighted on the map is not
/// decided by the LLM: it comes from the results of the tools.
pub async fn synthesize_run(ctx: &Ctx, input: SynthesisInput<'_>) -> Result<Value> {
    let settings = ctx.settings();
    let max_items = settings.synthesizer_max_items.max(1) as usize;
    let user_prompt = build_synthesizer_user_prompt(&input, &settings.response_language, max_items);
    let schema = synthesis_schema();
    let result = chat_completion_json(
        ctx,
        ChatRequest {
            temperature: 0.1,
            timeout: Some(settings.synthesizer_timeout_seconds),
            json_schema: Some(&schema),
            schema_name: "synthesis",
            strict: true,
            ..ChatRequest::new(SYNTHESIZER_SYSTEM_PROMPT, &user_prompt)
        },
    )
    .await?;
    let final_text = result.get("final_text").filter(|text| truthy(text)).map(py_str).unwrap_or_default();
    Ok(json!({"final_text": final_text}))
}
