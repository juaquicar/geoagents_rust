//! Small helpers shared by the crates.

use std::time::Instant;

use serde_json::Value;

use crate::JsonMap;

/// Python-like truthiness of a JSON value (`if value:`).
pub fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `float(value)` for JSON numbers and numeric strings.
pub fn as_f64(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

/// `int(value)` for JSON numbers (truncating) and numeric strings.
pub fn as_i64(value: &Value) -> Option<i64> {
    match value {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f.trunc() as i64)),
        Value::String(s) => s.trim().parse().ok(),
        Value::Bool(b) => Some(*b as i64),
        _ => None,
    }
}

/// `str(args.get(key) or "")`, trimmed.
pub fn arg_str(args: &JsonMap, key: &str) -> String {
    match args.get(key) {
        Some(Value::String(s)) => s.trim().to_string(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

/// `float(args.get(key) or default)`.
pub fn arg_f64(args: &JsonMap, key: &str, default: f64) -> f64 {
    args.get(key).filter(|v| truthy(v)).and_then(as_f64).unwrap_or(default)
}

/// `int(args.get(key) or default)`.
pub fn arg_i64(args: &JsonMap, key: &str, default: i64) -> i64 {
    args.get(key).filter(|v| truthy(v)).and_then(as_i64).unwrap_or(default)
}

/// `bool(args.get(key) or False)`.
pub fn arg_bool(args: &JsonMap, key: &str) -> bool {
    args.get(key).map(truthy).unwrap_or(false)
}

/// String items of a JSON array (`layer.get("fields", [])`).
pub fn str_list(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
        .unwrap_or_default()
}

/// JSON text with the keys of every object sorted (`json.dumps(sort_keys=True)`).
pub fn to_sorted_json(value: &Value) -> String {
    fn sort(value: &Value) -> Value {
        match value {
            Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                Value::Object(keys.into_iter().map(|k| (k.clone(), sort(&map[k]))).collect())
            }
            Value::Array(items) => Value::Array(items.iter().map(sort).collect()),
            other => other.clone(),
        }
    }
    sort(value).to_string()
}

/// First `max` characters of a text (Python `text[:max]`).
pub fn truncate_chars(text: &str, max: usize) -> String {
    text.chars().take(max).collect()
}

pub fn elapsed_ms(started: Instant) -> i64 {
    started.elapsed().as_millis() as i64
}

/// A JSON number from a float; NaN and infinities become null.
pub fn num(value: f64) -> Value {
    serde_json::Number::from_f64(value).map(Value::Number).unwrap_or(Value::Null)
}
