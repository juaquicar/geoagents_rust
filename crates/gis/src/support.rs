//! Helpers shared by the GIS tools: Python-compatible coercions of tool
//! arguments, attribute-filter validation and the SQL fragments that several
//! tools repeat.

use std::collections::HashSet;

use anyhow::{anyhow, bail, Result};
use geoagents_common::gis::quote_col;
use geoagents_common::util::{str_list, truthy};
use geoagents_common::{JsonMap, P};
use serde_json::{json, Value};

/// GeoJSON texts longer than this are cut, so a mistake cannot produce a
/// gigantic payload.
pub const GEOJSON_MAX_CHARS: usize = 20_000;

// ── Python-like coercions ──────────────────────────────────────────────────

/// `repr(float)`: `5.0`, `2.5`, `1e+16`, `1e-05`.
pub fn py_float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    let text = format!("{value:?}");
    // Rust switches to exponent notation at the same magnitudes as Python,
    // but writes `1e16` / `1e-5` where Python writes `1e+16` / `1e-05`.
    match text.split_once('e') {
        Some((mantissa, exponent)) => {
            let (sign, digits) = match exponent.strip_prefix('-') {
                Some(digits) => ('-', digits),
                None => ('+', exponent),
            };
            format!("{mantissa}e{sign}{digits:0>2}")
        }
        None => text,
    }
}

/// `str(value)` for a JSON value.
pub fn py_str(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                n.to_string()
            } else {
                py_float_repr(n.as_f64().unwrap_or(f64::NAN))
            }
        }
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn py_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// `float(value)`, with the error Python would raise.
pub fn py_float(value: &Value) -> Result<f64> {
    match value {
        Value::Number(n) => n.as_f64().ok_or_else(|| anyhow!("number out of range: {n}")),
        Value::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
        Value::String(s) => s
            .trim()
            .parse::<f64>()
            .map_err(|_| anyhow!("could not convert string to float: '{s}'")),
        other => bail!(
            "float() argument must be a string or a real number, not '{}'",
            py_type_name(other)
        ),
    }
}

/// `float(obj[key])`: a missing key is an error (`KeyError`).
pub fn required_f64(obj: &Value, key: &str) -> Result<f64> {
    match obj.get(key) {
        Some(value) => py_float(value),
        None => {
            if obj.is_object() {
                bail!("'{key}'")
            }
            bail!("'{}' object is not subscriptable", py_type_name(obj))
        }
    }
}

// ── Bounding boxes ─────────────────────────────────────────────────────────

/// A 4326 bbox as given by the caller: west, south, east, north.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bbox {
    pub west: f64,
    pub south: f64,
    pub east: f64,
    pub north: f64,
}

impl Bbox {
    pub fn parse(bbox: &Value) -> Result<Bbox> {
        Ok(Bbox {
            west: required_f64(bbox, "west")?,
            south: required_f64(bbox, "south")?,
            east: required_f64(bbox, "east")?,
            north: required_f64(bbox, "north")?,
        })
    }

    /// `args.get("bbox")` when it is optional: an empty or missing one is None.
    pub fn optional(args: &JsonMap) -> Result<Option<Bbox>> {
        args.get("bbox").filter(|v| truthy(v)).map(Bbox::parse).transpose()
    }

    /// The four envelope parameters, in the order `ST_MakeEnvelope` takes them.
    pub fn params(&self) -> Vec<P> {
        vec![P::Float(self.west), P::Float(self.south), P::Float(self.east), P::Float(self.north)]
    }

    pub fn to_json(&self) -> Value {
        json!({"west": self.west, "south": self.south, "east": self.east, "north": self.north})
    }
}

/// `bbox.to_json()` or null.
pub fn bbox_json(bbox: Option<&Bbox>) -> Value {
    bbox.map(Bbox::to_json).unwrap_or(Value::Null)
}

// ── Attribute filters ──────────────────────────────────────────────────────

/// `args.get(key) or {}`, which must be an object. `Err` carries the text of
/// the failed result.
pub fn filters_arg(args: &JsonMap, key: &str) -> std::result::Result<JsonMap, String> {
    match args.get(key).filter(|v| truthy(v)) {
        None => Ok(JsonMap::new()),
        Some(Value::Object(map)) => Ok(map.clone()),
        Some(_) => Err(format!("{key} must be an object")),
    }
}

/// `set(layer.get("filter_fields") or [])`.
pub fn filter_fields(layer: &Value) -> HashSet<String> {
    str_list(layer.get("filter_fields")).into_iter().collect()
}

/// Drops the filters whose value is not supported: null (an optional field
/// left empty), objects (range expressions such as `{"gt": x}`) and booleans
/// (they fail against numeric columns: `bigint = boolean`).
pub fn drop_unsupported_filters(filters: &JsonMap) -> JsonMap {
    filters
        .iter()
        .filter(|(_, v)| !v.is_null() && !v.is_object() && !v.is_boolean())
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

/// First filter key that the layer does not allow.
pub fn first_disallowed<'a>(filters: &'a JsonMap, allowed: &HashSet<String>) -> Option<&'a str> {
    filters.keys().map(String::as_str).find(|k| !allowed.contains(*k))
}

/// str, int, float, bool or null.
pub fn is_scalar(value: &Value) -> bool {
    !value.is_array() && !value.is_object()
}

/// Filter value as a query parameter with numbers sent as text: PostgreSQL
/// casts a text literal to a number implicitly, but not a number to varchar
/// ("operator does not exist").
///
/// `bools_as_text` mirrors the tools whose Python code also stringifies the
/// booleans found inside a list (`True` / `False`).
pub fn text_number_param(value: &Value, bools_as_text: bool) -> P {
    match value {
        Value::Number(_) => P::Text(py_str(value)),
        Value::Bool(_) if bools_as_text => P::Text(py_str(value)),
        other => P::from_json(other),
    }
}

/// Appends the `col = %s` / `col IN (...)` clauses of already validated
/// filters, with numbers sent as text. An empty list is no filter.
pub fn push_filter_clauses(
    filters: &JsonMap,
    prefix: &str,
    bools_as_text: bool,
    where_clauses: &mut Vec<String>,
    params: &mut Vec<P>,
) {
    for (key, value) in filters {
        match value {
            Value::Array(items) => {
                if items.is_empty() {
                    continue;
                }
                let placeholders = vec!["%s"; items.len()].join(", ");
                where_clauses.push(format!("{prefix}{} IN ({placeholders})", quote_col(key)));
                params.extend(items.iter().map(|item| text_number_param(item, bools_as_text)));
            }
            other => {
                where_clauses.push(format!("{prefix}{} = %s", quote_col(key)));
                params.push(text_number_param(other, bools_as_text));
            }
        }
    }
}

// ── SQL fragments ──────────────────────────────────────────────────────────

/// `"id", "field1", ...` of a layer.
pub fn select_fields_sql(id_col: &str, fields: &[String]) -> String {
    std::iter::once(quote_col(id_col))
        .chain(fields.iter().map(|f| quote_col(f)))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Centroid as lon/lat in 4326.
pub fn centroid_sql(geom4326: &str) -> String {
    format!(
        "ST_X(ST_Centroid({geom4326}))::float AS lon, \
         ST_Y(ST_Centroid({geom4326}))::float AS lat"
    )
}

/// Geometry type, dimension and metrics in metres (through geography, which
/// needs 4326).
pub fn metrics_sql(qgeom: &str, geom4326: &str) -> String {
    format!(
        "GeometryType({qgeom}) AS geom_type, \
         ST_Dimension({qgeom})::int AS geom_dim, \
         CASE WHEN ST_Dimension({qgeom}) = 1 THEN ST_Length({geom4326}::geography)::float \
              ELSE 0::float END AS length_m, \
         CASE WHEN ST_Dimension({qgeom}) = 2 THEN ST_Area({geom4326}::geography)::float \
              ELSE 0::float END AS area_m2"
    )
}

/// `, ST_AsGeoJSON(...) AS geom_geojson` (always 4326), optionally simplified
/// by a tolerance in metres. Returns the fragment and its parameters; both
/// empty without `include_geom`.
pub fn geom_geojson_sql(include_geom: bool, simplify_meters: f64, qgeom: &str, geom4326: &str) -> (String, Vec<P>) {
    if !include_geom {
        return (String::new(), vec![]);
    }
    if simplify_meters > 0.0 {
        (
            format!(
                ", ST_AsGeoJSON(ST_Transform(ST_SimplifyPreserveTopology(\
                 ST_Transform({qgeom}, 3857), %s), 4326)) AS geom_geojson"
            ),
            vec![P::Float(simplify_meters)],
        )
    } else {
        (format!(", ST_AsGeoJSON({geom4326}) AS geom_geojson"), vec![])
    }
}

/// A GeoJSON text cut to [`GEOJSON_MAX_CHARS`] characters.
pub fn truncate_geojson_text(text: &str) -> Option<String> {
    (text.chars().count() > GEOJSON_MAX_CHARS)
        .then(|| format!("{}...(truncated)", text.chars().take(GEOJSON_MAX_CHARS).collect::<String>()))
}

/// Cuts the oversized GeoJSON texts found under `key` in the rows.
pub fn truncate_geojson(items: &mut [JsonMap], key: &str) {
    for item in items {
        let cut = item.get(key).and_then(Value::as_str).and_then(truncate_geojson_text);
        if let Some(cut) = cut {
            item.insert(key.to_string(), Value::String(cut));
        }
    }
}

/// Rows as a JSON array.
pub fn rows_json(rows: Vec<JsonMap>) -> Value {
    Value::Array(rows.into_iter().map(Value::Object).collect())
}

/// `{"type": "object", "properties": {west, south, east, north}, "required": [...]}`.
pub fn bbox_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "west": {"type": "number"},
            "south": {"type": "number"},
            "east": {"type": "number"},
            "north": {"type": "number"},
        },
        "required": ["west", "south", "east", "north"],
    })
}

/// `{"type": "object", "properties": {lon, lat}, "required": ["lon", "lat"]}`.
pub fn point_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "lon": {"type": "number"},
            "lat": {"type": "number"},
        },
        "required": ["lon", "lat"],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_str_of_json_values() {
        assert_eq!(py_str(&json!(5)), "5");
        assert_eq!(py_str(&json!(5.0)), "5.0");
        assert_eq!(py_str(&json!(2.5)), "2.5");
        assert_eq!(py_str(&json!(1e16)), "1e+16");
        assert_eq!(py_str(&json!(1.5e-5)), "1.5e-05");
        assert_eq!(py_str(&json!(0.0001)), "0.0001");
        assert_eq!(py_str(&json!(true)), "True");
        assert_eq!(py_str(&Value::Null), "None");
        assert_eq!(py_str(&json!("x")), "x");
    }

    #[test]
    fn float_coercion_matches_python() {
        assert_eq!(py_float(&json!("2.5")).unwrap(), 2.5);
        assert_eq!(py_float(&json!(true)).unwrap(), 1.0);
        assert_eq!(
            py_float(&Value::Null).unwrap_err().to_string(),
            "float() argument must be a string or a real number, not 'NoneType'"
        );
        assert_eq!(required_f64(&json!({}), "west").unwrap_err().to_string(), "'west'");
    }

    #[test]
    fn unsupported_filters_are_dropped() {
        let filters = json!({"a": null, "b": {"gt": 1}, "c": true, "d": 5, "e": ["x"]});
        let kept = drop_unsupported_filters(filters.as_object().unwrap());
        assert_eq!(kept.keys().collect::<Vec<_>>(), vec!["d", "e"]);
    }

    #[test]
    fn filter_clauses_send_numbers_as_text() {
        let filters = json!({"kind": ["a", 2, true], "n": 5.0, "empty": []});
        let (mut clauses, mut params) = (vec![], vec![]);
        push_filter_clauses(filters.as_object().unwrap(), "t.", false, &mut clauses, &mut params);
        assert_eq!(clauses, vec!["t.\"kind\" IN (%s, %s, %s)", "t.\"n\" = %s"]);
        assert_eq!(
            params,
            vec![P::Text("a".into()), P::Text("2".into()), P::Bool(true), P::Text("5.0".into())]
        );
    }

    #[test]
    fn geojson_is_truncated_by_characters() {
        let long = "é".repeat(GEOJSON_MAX_CHARS + 5);
        let mut rows = vec![json!({"geom_geojson": long, "id": 1}).as_object().unwrap().clone()];
        truncate_geojson(&mut rows, "geom_geojson");
        let cut = rows[0]["geom_geojson"].as_str().unwrap();
        assert_eq!(cut.chars().count(), GEOJSON_MAX_CHARS + "...(truncated)".len());
        assert!(cut.ends_with("...(truncated)"));
    }
}
