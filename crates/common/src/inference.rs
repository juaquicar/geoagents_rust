//! Inference of the geometry kind of a layer and of the layer a goal talks
//! about, from names and explicit geometry metadata.

use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

const POINT_HINTS: &[&str] = &[
    "point", "points", "pto", "ptos", "node", "nodes", "cpe", "cto", "ont", "device", "devices",
    "marker", "markers", "punto", "puntos", "nodo", "nodos",
];

const POLYGON_HINTS: &[&str] = &[
    "polygon", "polygons", "zona", "zonas", "area", "areas", "sector", "sectors", "parcel",
    "parcela", "parcelas", "poligono", "poligonos", "polígono", "polígonos",
];

const LINE_HINTS: &[&str] = &[
    "line", "lines", "linea", "lineas", "línea", "líneas", "segment", "segments", "tramo",
    "tramos", "link", "links", "cable", "cables", "route", "routes", "ruta", "rutas", "red",
    "network",
];

const GOAL_TERMS: &[(&str, &[&str])] = &[
    (
        "point",
        &["punto", "puntos", "point", "points", "nodo", "nodos", "cto", "cpe", "ont", "dispositivo", "dispositivos"],
    ),
    (
        "line",
        &[
            "linea", "línea", "lineas", "líneas", "line", "lines", "tramo", "tramos", "segmento",
            "segmentos", "cable", "cables", "ruta", "rutas", "red", "network",
        ],
    ),
    (
        "polygon",
        &[
            "zona", "zonas", "area", "areas", "poligono", "polígono", "poligonos", "polígonos",
            "polygon", "polygons", "sector", "sectores", "parcela", "parcelas",
        ],
    ),
];

const EXPLICIT_GEOMETRY_KEYS: &[&str] = &[
    "geometry_kind", "geom_family", "geometry_family", "geometry_type", "geometry_types",
    "geom_type", "geom_types", "kind",
];

const KINDS: [&str; 3] = ["point", "polygon", "line"];

/// Lowercase, trimmed and without accents.
pub fn normalize_text(text: &str) -> String {
    text.trim()
        .to_lowercase()
        .nfkd()
        .filter(|ch| !unicode_normalization::char::is_combining_mark(*ch))
        .collect()
}

fn value_text(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn layer_text(layer: &Value, key: &str) -> String {
    layer.get(key).map(value_text).unwrap_or_default()
}

fn text_blob(layer: &Value) -> String {
    let joined = |key: &str| crate::util::str_list(layer.get(key)).join(" ");
    [layer_text(layer, "name"), layer_text(layer, "table"), joined("fields"), joined("filter_fields")]
        .iter()
        .filter(|part| !part.is_empty())
        .map(|part| normalize_text(part))
        .collect::<Vec<_>>()
        .join(" ")
}

fn map_geometry_token_to_kind(token: &Value) -> Option<&'static str> {
    let token = normalize_text(&value_text(token));
    if token.is_empty() {
        return None;
    }
    if token.contains("point") {
        return Some("point");
    }
    if ["line", "edge", "arc"].iter().any(|part| token.contains(part)) {
        return Some("line");
    }
    if ["polygon", "area", "surface"].iter().any(|part| token.contains(part)) {
        return Some("polygon");
    }
    None
}

pub fn extract_explicit_layer_kind(layer: &Value) -> Option<&'static str> {
    for key in EXPLICIT_GEOMETRY_KEYS {
        match layer.get(*key) {
            None | Some(Value::Null) => continue,
            Some(Value::Array(items)) => {
                if let Some(kind) = items.iter().find_map(map_geometry_token_to_kind) {
                    return Some(kind);
                }
            }
            Some(value) => {
                if let Some(kind) = map_geometry_token_to_kind(value) {
                    return Some(kind);
                }
            }
        }
    }
    None
}

/// Score of the layer for a kind (`point`, `polygon` or `line`).
pub fn score_layer_kind(layer: &Value, kind: &str) -> i64 {
    if let Some(explicit) = extract_explicit_layer_kind(layer) {
        return if explicit == kind { 100 } else { 0 };
    }
    let hints = match kind {
        "point" => POINT_HINTS,
        "polygon" => POLYGON_HINTS,
        "line" => LINE_HINTS,
        _ => return 0,
    };
    let text = text_blob(layer);
    let name = normalize_text(&layer_text(layer, "name"));
    let table = normalize_text(&layer_text(layer, "table"));
    let mut score = 0;
    for hint in hints {
        let hint = normalize_text(hint);
        if text.contains(&hint) {
            score += 1;
        }
        if !hint.is_empty() && name.contains(&hint) {
            score += 2;
        }
        if !hint.is_empty() && table.contains(&hint) {
            score += 1;
        }
    }
    score
}

/// `point`, `polygon`, `line` or `unknown`.
pub fn classify_layer_kind(layer: &Value) -> &'static str {
    if let Some(kind) = extract_explicit_layer_kind(layer) {
        return kind;
    }
    // First maximum in the order point, polygon, line (as Python's max()).
    let mut best = ("unknown", 0);
    for kind in KINDS {
        let score = score_layer_kind(layer, kind);
        if score > best.1 {
            best = (kind, score);
        }
    }
    best.0
}

fn sorted_candidates(catalog: &[Value], kind: &str) -> Vec<String> {
    let mut candidates: Vec<(i64, String)> = catalog
        .iter()
        .map(|layer| (score_layer_kind(layer, kind), layer_text(layer, "name")))
        .collect();
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    candidates.into_iter().filter(|(score, name)| *score > 0 && !name.is_empty()).map(|(_, name)| name).collect()
}

/// Kinds the goal mentions, in the order they appear.
fn goal_kind_mentions(goal: &str) -> Vec<&'static str> {
    let goal = normalize_text(goal);
    let mut hits: Vec<(usize, &'static str)> = GOAL_TERMS
        .iter()
        .filter_map(|(kind, terms)| {
            terms
                .iter()
                .filter_map(|term| goal.find(&normalize_text(term)))
                .min()
                // Character position, as Python's str.find.
                .map(|byte_pos| (goal[..byte_pos].chars().count(), *kind))
        })
        .collect();
    hits.sort_by_key(|(pos, _)| *pos);
    hits.into_iter().map(|(_, kind)| kind).collect()
}

fn find_best_layer_of_kind(catalog: &[Value], kind: &str) -> Option<String> {
    sorted_candidates(catalog, kind).into_iter().next()
}

fn choose_best_layer_for_goal(goal: &str, catalog: &[Value]) -> Option<String> {
    let requested = goal_kind_mentions(goal);
    let fallback: Vec<&str> =
        ["point", "line", "polygon"].into_iter().filter(|kind| !requested.contains(kind)).collect();
    for kind in requested.iter().copied().chain(fallback) {
        if let Some(layer) = find_best_layer_of_kind(catalog, kind) {
            return Some(layer);
        }
    }
    catalog.first().map(|layer| layer_text(layer, "name")).filter(|name| !name.is_empty())
}

pub fn find_best_point_layer(catalog: &[Value]) -> Option<String> {
    find_best_layer_of_kind(catalog, "point")
}

pub fn find_best_polygon_layer(catalog: &[Value]) -> Option<String> {
    find_best_layer_of_kind(catalog, "polygon")
}

pub fn find_best_line_layer(catalog: &[Value]) -> Option<String> {
    find_best_layer_of_kind(catalog, "line")
}

pub fn infer_nearby_layer(goal: &str, catalog: &[Value]) -> Option<String> {
    choose_best_layer_for_goal(goal, catalog)
}

pub fn infer_query_layer(goal: &str, catalog: &[Value]) -> Option<String> {
    choose_best_layer_for_goal(goal, catalog)
}

pub fn infer_network_layer(goal: &str, catalog: &[Value]) -> Option<String> {
    find_best_line_layer(catalog).or_else(|| choose_best_layer_for_goal(goal, catalog))
}

/// `(source_layer, target_layer)` for an intersection the goal describes.
pub fn infer_intersection_layers(goal: &str, catalog: &[Value]) -> (Option<String>, Option<String>) {
    let mut requested = goal_kind_mentions(goal);
    if requested.len() < 2 {
        for kind in ["point", "polygon"] {
            if !requested.contains(&kind) {
                requested.push(kind);
            }
        }
    }
    requested.truncate(2);

    let mut source = requested.first().and_then(|kind| find_best_layer_of_kind(catalog, kind));
    let mut target = requested.get(1).and_then(|kind| find_best_layer_of_kind(catalog, kind));

    if source == target {
        for kind in ["point", "line", "polygon"] {
            if sorted_candidates(catalog, kind).is_empty() || Some(&kind) == requested.first() {
                continue;
            }
            target = find_best_layer_of_kind(catalog, kind);
            if target.is_some() && target != source {
                break;
            }
        }
    }

    // Fallback: any other available layer.
    let names: Vec<String> =
        catalog.iter().map(|layer| layer_text(layer, "name")).filter(|name| !name.is_empty()).collect();
    if source.is_none() {
        source = names.first().cloned();
    }
    if (target.is_none() || target == source) && names.len() >= 2 {
        target = names.iter().find(|name| Some(*name) != source.as_ref()).cloned();
    }
    (source, target)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn catalog() -> Vec<Value> {
        vec![
            json!({"name": "demo_points", "table": "demo_points", "geometry_kind": "point"}),
            json!({"name": "demo_polygons", "table": "demo_polygons", "geometry_kind": "polygon"}),
            json!({"name": "demo_lines", "table": "demo_lines", "geometry_kind": "line"}),
        ]
    }

    #[test]
    fn classifies_by_explicit_kind_and_by_name() {
        assert_eq!(classify_layer_kind(&json!({"name": "x", "geometry_type": "MULTILINESTRING"})), "line");
        assert_eq!(classify_layer_kind(&json!({"name": "parcelas_urbanas"})), "polygon");
        assert_eq!(classify_layer_kind(&json!({"name": "cto_boxes"})), "point");
        assert_eq!(classify_layer_kind(&json!({"name": "xyz"})), "unknown");
    }

    #[test]
    fn infers_layers_from_goal() {
        let catalog = catalog();
        assert_eq!(infer_query_layer("lista las zonas", &catalog).as_deref(), Some("demo_polygons"));
        assert_eq!(infer_nearby_layer("qué hay cerca", &catalog).as_deref(), Some("demo_points"));
        assert_eq!(infer_network_layer("ruta entre A y B", &catalog).as_deref(), Some("demo_lines"));
        assert_eq!(
            infer_intersection_layers("qué líneas cruzan las zonas", &catalog),
            (Some("demo_lines".into()), Some("demo_polygons".into()))
        );
        assert_eq!(
            infer_intersection_layers("intersecciones", &catalog),
            (Some("demo_points".into()), Some("demo_polygons".into()))
        );
    }
}
