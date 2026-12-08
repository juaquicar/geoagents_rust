//! Python-compatible formatting of JSON values.
//!
//! The prompts sent to the LLM and the texts built from tool results must be
//! the same as the ones the Python GeoAgents produces: `str()` / `repr()` of
//! values, `f"{x:.1f}"`, `round(x, n)` and `json.dumps` (whose float notation
//! differs from `serde_json`'s for very small and very large numbers).

use geoagents_common::JsonMap;
use serde_json::Value;

/// Python truthiness (`if value:`).
pub use geoagents_common::util::truthy;

/// `repr(x)` of a float: shortest representation that round-trips, with an
/// exponent below 1e-4 and from 1e16.
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    // `{:e}` gives the shortest round-trip digits: "-1.2345e-5".
    let sci = format!("{:e}", x.abs());
    let (mantissa, exp) = sci.split_once('e').expect("exponent");
    let exp: i32 = exp.parse().expect("exponent digits");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let sign = if x < 0.0 { "-" } else { "" };
    // Position of the decimal point: value = 0.DIGITS x 10^decpt.
    let decpt = exp + 1;
    if decpt <= -4 || decpt > 16 {
        let mut out = String::from(sign);
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        out.push_str(&format!("{:02}", exp.abs()));
        return out;
    }
    let mut out = String::from(sign);
    if decpt <= 0 {
        out.push_str("0.");
        out.push_str(&"0".repeat((-decpt) as usize));
        out.push_str(&digits);
    } else if (decpt as usize) >= digits.len() {
        out.push_str(&digits);
        out.push_str(&"0".repeat(decpt as usize - digits.len()));
        out.push_str(".0");
    } else {
        out.push_str(&digits[..decpt as usize]);
        out.push('.');
        out.push_str(&digits[decpt as usize..]);
    }
    out
}

fn number_str(n: &serde_json::Number) -> String {
    if n.is_f64() {
        float_repr(n.as_f64().unwrap_or(0.0))
    } else {
        n.to_string()
    }
}

/// True for the characters `repr()` writes as an escape.
fn is_unprintable(c: char) -> bool {
    c.is_control()
        || matches!(
            c,
            '\u{a0}' | '\u{ad}' | '\u{1680}' | '\u{2000}'..='\u{200f}' | '\u{2028}'..='\u{202f}'
                | '\u{205f}'..='\u{2064}' | '\u{3000}' | '\u{feff}'
        )
}

fn str_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if is_unprintable(c) => {
                let code = c as u32;
                if code < 0x100 {
                    out.push_str(&format!("\\x{code:02x}"));
                } else if code < 0x10000 {
                    out.push_str(&format!("\\u{code:04x}"));
                } else {
                    out.push_str(&format!("\\U{code:08x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// `repr(value)`: `'text'`, `None`, `True`, `[1, 'a']`, `{'k': 1.0}`.
pub fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => number_str(n),
        Value::String(s) => str_repr(s),
        Value::Array(items) => {
            format!("[{}]", items.iter().map(py_repr).collect::<Vec<_>>().join(", "))
        }
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter().map(|(k, v)| format!("{}: {}", str_repr(k), py_repr(v))).collect::<Vec<_>>().join(", ")
        ),
    }
}

/// `str(value)`, what an f-string writes: as `repr` except for a text itself.
pub fn py_str(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => py_repr(other),
    }
}

/// `str(x)` of an optional value (`None` when missing).
pub fn py_str_opt(value: Option<&Value>) -> String {
    value.map(py_str).unwrap_or_else(|| "None".into())
}

/// `repr()` of a list of texts: `['a', 'b']`.
pub fn str_list_repr<S: AsRef<str>>(items: &[S]) -> String {
    format!("[{}]", items.iter().map(|s| str_repr(s.as_ref())).collect::<Vec<_>>().join(", "))
}

/// The number behind a JSON number or boolean (`True` is 1 in Python).
pub fn as_number(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

/// True for what Python calls an `int` (booleans included).
pub fn is_int(value: &Value) -> bool {
    match value {
        Value::Number(n) => n.is_i64() || n.is_u64(),
        Value::Bool(_) => true,
        _ => false,
    }
}

/// `int(value)`: integers, floats (truncated), booleans and integer texts.
pub fn py_int(value: &Value) -> Option<i64> {
    match value {
        Value::Number(n) => match n.as_i64() {
            Some(i) => Some(i),
            None => n.as_f64().filter(|f| f.is_finite()).map(|f| f.trunc() as i64),
        },
        Value::Bool(b) => Some(*b as i64),
        Value::String(s) => s.trim().replace('_', "").parse().ok(),
        _ => None,
    }
}

/// `float(value)`: numbers, booleans and numeric texts.
pub fn py_float(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Value::String(s) => {
            let text = s.trim().replace('_', "");
            match text.to_ascii_lowercase().as_str() {
                "inf" | "+inf" | "infinity" | "+infinity" => Some(f64::INFINITY),
                "-inf" | "-infinity" => Some(f64::NEG_INFINITY),
                "nan" | "+nan" | "-nan" => Some(f64::NAN),
                _ => text.parse().ok(),
            }
        }
        _ => None,
    }
}

/// `min(a, b)` of Python: the first one unless the second is smaller.
pub fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// `max(a, b)` of Python: the first one unless the second is greater.
pub fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// `f"{x:.{prec}f}"`.
pub fn fixed(x: f64, prec: usize) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    format!("{x:.prec$}")
}

/// `f"{x:,.{prec}f}"`: fixed decimals with thousands separators.
pub fn thousands(x: f64, prec: usize) -> String {
    let text = fixed(x, prec);
    if !x.is_finite() {
        return text;
    }
    let (sign, rest) = match text.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", text.as_str()),
    };
    let (int_part, frac_part) = match rest.split_once('.') {
        Some((i, f)) => (i, Some(f)),
        None => (rest, None),
    };
    let mut grouped = String::new();
    for (i, ch) in int_part.chars().enumerate() {
        if i > 0 && (int_part.len() - i) % 3 == 0 {
            grouped.push(',');
        }
        grouped.push(ch);
    }
    match frac_part {
        Some(frac) => format!("{sign}{grouped}.{frac}"),
        None => format!("{sign}{grouped}"),
    }
}

/// `f"{value:.{prec}f}"` of a JSON value. Python fails on a value that is not
/// a number; here it is written as it is.
pub fn fixed_value(value: &Value, prec: usize) -> String {
    match as_number(value) {
        Some(x) => fixed(x, prec),
        None => py_str(value),
    }
}

/// `f"{value:,.{prec}f}"` of a JSON value.
pub fn thousands_value(value: &Value, prec: usize) -> String {
    match as_number(value) {
        Some(x) => thousands(x, prec),
        None => py_str(value),
    }
}

/// `round(x, ndigits)` of a float: correctly rounded on its decimal expansion.
pub fn round_float(x: f64, ndigits: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.ndigits$}").parse().unwrap_or(x)
}

/// `sum(values)` of Python 3.12+: compensated (Neumaier) summation of floats.
pub fn py_sum(values: &[f64]) -> f64 {
    let (mut total, mut comp) = (0.0_f64, 0.0_f64);
    for &x in values {
        let t = total + x;
        if total.abs() >= x.abs() {
            comp += (total - t) + x;
        } else {
            comp += (x - t) + total;
        }
        total = t;
    }
    if comp != 0.0 && comp.is_finite() {
        total += comp;
    }
    total
}

/// `a == b` of Python over JSON values: numbers compare by value (`1 == 1.0`,
/// `True == 1`), the rest structurally.
pub fn py_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Null, Value::Null) => true,
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| py_eq(p, q)),
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| py_eq(v, w)))
        }
        _ => match (as_number(a), as_number(b)) {
            (Some(x), Some(y)) => x == y,
            _ => false,
        },
    }
}

fn dump_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn dump(out: &mut String, value: &Value, item_sep: &str, key_sep: &str) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&number_str(n)),
        Value::String(s) => dump_string(out, s),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                dump(out, item, item_sep, key_sep);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                dump_string(out, key);
                out.push_str(key_sep);
                dump(out, item, item_sep, key_sep);
            }
            out.push('}');
        }
    }
}

/// `json.dumps(value, ensure_ascii=False, separators=(",", ":"))`.
pub fn dumps_compact(value: &Value) -> String {
    let mut out = String::new();
    dump(&mut out, value, ",", ":");
    out
}

/// `json.dumps(value, ensure_ascii=False)`, with the default `", "` and `": "`.
pub fn dumps_spaced(value: &Value) -> String {
    let mut out = String::new();
    dump(&mut out, value, ", ", ": ");
    out
}

/// `a or b or ...`: the first truthy value, or the last one.
pub fn first_truthy<'a>(candidates: &[Option<&'a Value>]) -> Option<&'a Value> {
    let mut last = None;
    for candidate in candidates {
        last = *candidate;
        if candidate.is_some_and(truthy) {
            return last;
        }
    }
    last
}

/// `d.get(key)`, where a missing key and an explicit null are both None.
pub fn get<'a>(map: &'a JsonMap, key: &str) -> Option<&'a Value> {
    map.get(key).filter(|v| !v.is_null())
}

/// `d.get(a) or d.get(b) or ...` as an owned value (null for None).
pub fn get_or(map: &JsonMap, keys: &[&str]) -> Value {
    let candidates: Vec<Option<&Value>> = keys.iter().map(|key| map.get(*key)).collect();
    first_truthy(&candidates).cloned().unwrap_or(Value::Null)
}

/// `d.get(key, default)`: the default only when the key is missing.
pub fn get_default(map: &JsonMap, key: &str, default: Value) -> Value {
    map.get(key).cloned().unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn float_repr_matches_python() {
        for (x, expected) in [
            (1.0, "1.0"),
            (0.1, "0.1"),
            (-6.055, "-6.055"),
            (250.0, "250.0"),
            (1234.56789, "1234.56789"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.5e-7, "1.5e-07"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.2345678901234567e20, "1.2345678901234567e+20"),
            (123456789012345.6, "123456789012345.6"),
            (1e100, "1e+100"),
            (-2.5e-10, "-2.5e-10"),
            (0.0, "0.0"),
            (5e-324, "5e-324"),
        ] {
            assert_eq!(float_repr(x), expected);
        }
    }

    #[test]
    fn str_and_repr_match_python() {
        assert_eq!(py_str(&json!("a'b")), "a'b");
        assert_eq!(py_repr(&json!("a'b")), "\"a'b\"");
        assert_eq!(py_repr(&json!("a'b\"c")), "'a\\'b\"c'");
        assert_eq!(py_repr(&json!("línea\n")), "'línea\\n'");
        assert_eq!(py_str(&json!(null)), "None");
        assert_eq!(py_str(&json!(true)), "True");
        assert_eq!(py_str(&json!(100)), "100");
        assert_eq!(py_str(&json!(100.0)), "100.0");
        assert_eq!(py_str(&json!([1, 2.0, "x", null, false])), "[1, 2.0, 'x', None, False]");
        assert_eq!(py_str(&json!({"category_n": "Fiber", "n": 3})), "{'category_n': 'Fiber', 'n': 3}");
        assert_eq!(str_list_repr(&["spatial.nearby"]), "['spatial.nearby']");
    }

    #[test]
    fn fixed_and_thousands_match_python() {
        assert_eq!(fixed(12.3, 1), "12.3");
        assert_eq!(fixed(2.345, 4), "2.3450");
        assert_eq!(fixed(412.0, 1), "412.0");
        assert_eq!(fixed(0.25, 1), "0.2");
        assert_eq!(fixed(0.35, 1), "0.3");
        assert_eq!(fixed(-6.0, 5), "-6.00000");
        assert_eq!(fixed_value(&json!(7), 1), "7.0");
        assert_eq!(thousands(1234567.891, 0), "1,234,568");
        assert_eq!(thousands(1234567.891, 1), "1,234,567.9");
        assert_eq!(thousands(999.5, 0), "1,000");
        assert_eq!(thousands(0.5, 0), "0");
        assert_eq!(thousands(2.5, 0), "2");
        assert_eq!(thousands(-1234.5, 1), "-1,234.5");
        assert_eq!(thousands(123.0, 0), "123");
        assert_eq!(thousands_value(&json!(1000), 0), "1,000");
    }

    #[test]
    fn round_matches_python() {
        assert_eq!(round_float(1234.56789012, 6), 1234.56789);
        assert_eq!(round_float(2.675, 2), 2.67);
        assert_eq!(round_float(0.5, 0), 0.0);
        assert_eq!(round_float(1.0, 4), 1.0);
        assert_eq!(round_float(1.0 / 3.0, 4), 0.3333);
        assert_eq!(json!(round_float(3.0 / 3.0, 4)).to_string(), "1.0");
    }

    #[test]
    fn sum_is_compensated() {
        assert_eq!(py_sum(&[0.1; 10]), 1.0);
        assert_eq!(py_sum(&[1e100, 1.0, -1e100]), 1.0);
        assert_eq!(py_sum(&[]), 0.0);
    }

    #[test]
    fn coercions_and_equality() {
        assert_eq!(py_int(&json!(" 12 ")), Some(12));
        assert_eq!(py_int(&json!(7.9)), Some(7));
        assert_eq!(py_int(&json!("7.9")), None);
        assert_eq!(py_int(&json!(null)), None);
        assert_eq!(py_float(&json!("1e3")), Some(1000.0));
        assert_eq!(py_float(&json!([1])), None);
        assert!(py_eq(&json!(50), &json!(50.0)));
        assert!(py_eq(&json!({"a": [1, 2]}), &json!({"a": [1.0, 2]})));
        assert!(!py_eq(&json!("50"), &json!(50)));
        assert_eq!(py_max(0.0, py_min(f64::NAN, 50.0)), 0.0);
    }

    #[test]
    fn dumps_matches_python() {
        let value = json!({"a": 1, "b": [1.0, 1e-5, 1e16, "ñ\"\n\u{1}"], "c": {"d": null, "e": true}});
        assert_eq!(
            dumps_compact(&value),
            "{\"a\":1,\"b\":[1.0,1e-05,1e+16,\"ñ\\\"\\n\\u0001\"],\"c\":{\"d\":null,\"e\":true}}"
        );
        assert_eq!(dumps_spaced(&json!({"a": [1, 2], "b": "x"})), "{\"a\": [1, 2], \"b\": \"x\"}");
    }
}
