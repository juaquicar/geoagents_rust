//! Argument handling and SQL fragments shared by the tools of this crate:
//! layer settings, bbox, limits and attribute filters.
//!
//! The helpers reproduce the Python semantics of the original tools
//! (`args.get(k) or default`, `str(value)`, `round()`), so that the same
//! arguments give the same SQL and the same results.

use std::collections::HashSet;

use anyhow::{anyhow, Result};
use geoagents_common::gis::{
    bbox_in_layer_srid, geom_to_4326, get_layer_srid, layer_geom_col, layer_id_col, quote_col, P,
};
use geoagents_common::util::{arg_i64, as_f64, str_list, truthy};
use geoagents_common::{Ctx, JsonMap, ToolResult};
use serde_json::{json, Value};

/// A failed result (`ToolResult(ok=False, error=...)`), ready to return.
pub fn fail(error: impl Into<String>) -> Result<ToolResult> {
    Ok(ToolResult::err(error))
}

/// `args.get(key)`: the raw value, null when missing.
pub fn raw(args: &JsonMap, key: &str) -> Value {
    args.get(key).cloned().unwrap_or(Value::Null)
}

/// `bool(args.get(key, default))`.
pub fn bool_arg(args: &JsonMap, key: &str, default: bool) -> bool {
    args.get(key).map(truthy).unwrap_or(default)
}

/// `max(min_value, min(int(args.get(key) or default), max_value))`.
pub fn clamped(args: &JsonMap, key: &str, default: i64, min_value: i64, max_value: i64) -> i64 {
    arg_i64(args, key, default).clamp(min_value, max_value)
}

/// Python `str(value)` of a JSON value.
pub fn py_str(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(n) => match (n.as_i64(), n.as_u64()) {
            (Some(i), _) => i.to_string(),
            (_, Some(u)) => u.to_string(),
            _ => py_float_repr(n.as_f64().unwrap_or(f64::NAN)),
        },
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Python `repr(float)`: shortest digits that round-trip, fixed notation for
/// exponents in [-4, 16) and scientific (`1e+16`, `1e-05`) outside.
pub fn py_float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    let sign = if value.is_sign_negative() { "-" } else { "" };
    let sci = format!("{:e}", value.abs());
    let (mantissa, exponent) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    if (-4..16).contains(&exponent) {
        if exponent >= 0 {
            let int_len = exponent as usize + 1;
            if digits.len() <= int_len {
                format!("{sign}{digits}{}.0", "0".repeat(int_len - digits.len()))
            } else {
                format!("{sign}{}.{}", &digits[..int_len], &digits[int_len..])
            }
        } else {
            format!("{sign}0.{}{digits}", "0".repeat((-exponent - 1) as usize))
        }
    } else {
        let mantissa = if digits.len() > 1 {
            format!("{}.{}", &digits[..1], &digits[1..])
        } else {
            digits
        };
        let exp_sign = if exponent < 0 { '-' } else { '+' };
        format!("{sign}{mantissa}e{exp_sign}{:02}", exponent.abs())
    }
}

/// Python `round(x)`: to the nearest integer, ties to even.
pub fn py_round(value: f64) -> i64 {
    value.round_ties_even() as i64
}

/// `input_schema` of a WGS84 bbox argument.
pub fn bbox_schema(description: &str) -> Value {
    json!({
        "type": "object",
        "description": description,
        "properties": {
            "west": {"type": "number"}, "south": {"type": "number"},
            "east": {"type": "number"}, "north": {"type": "number"},
        },
        "required": ["west", "south", "east", "north"],
    })
}

/// The bbox argument as `[west, south, east, north]`. `None` when it is
/// missing or empty; an error when a side is missing or is not a number
/// (where Python raises).
pub fn bbox_of(value: Option<&Value>) -> Result<Option<[f64; 4]>> {
    let Some(bbox) = value.filter(|v| truthy(v)) else {
        return Ok(None);
    };
    let mut sides = [0.0; 4];
    for (side, key) in sides.iter_mut().zip(["west", "south", "east", "north"]) {
        *side = bbox
            .get(key)
            .and_then(as_f64)
            .ok_or_else(|| anyhow!("bbox.{key} is required and must be a number"))?;
    }
    Ok(Some(sides))
}

/// Adds `ST_Intersects(geom, bbox)` (bbox in the SRID of the layer) to a WHERE.
pub fn push_bbox(geom: &str, srid: i64, bbox: [f64; 4], clauses: &mut Vec<String>, params: &mut Vec<P>) {
    clauses.push(format!("ST_Intersects({geom}, {})", bbox_in_layer_srid(srid)));
    params.extend(bbox.iter().map(|side| P::Float(*side)));
}

/// `params + extra`.
pub fn concat(parts: &[&[P]]) -> Vec<P> {
    parts.concat()
}

/// Settings of a layer, resolved once.
pub struct Layer {
    pub cfg: Value,
    /// `"schema"."table"`.
    pub table: String,
    pub geom_col: String,
    /// Quoted geometry column.
    pub qgeom: String,
    pub id_col: String,
    pub srid: i64,
    pub fields: Vec<String>,
    /// `filter_fields` as configured, without the id column.
    pub declared_filter_fields: HashSet<String>,
    /// Fields that can be filtered by: `filter_fields` plus the id column.
    pub filter_fields: HashSet<String>,
}

impl Layer {
    pub fn new(ctx: &Ctx, cfg: Value) -> Layer {
        let geom_col = layer_geom_col(&cfg).to_string();
        let id_col = layer_id_col(&cfg).to_string();
        let declared: HashSet<String> = str_list(cfg.get("filter_fields")).into_iter().collect();
        let mut filter_fields = declared.clone();
        filter_fields.insert(id_col.clone());
        Layer {
            table: ctx.qualified_table(&cfg),
            qgeom: quote_col(&geom_col),
            geom_col,
            id_col,
            srid: get_layer_srid(&cfg),
            fields: str_list(cfg.get("fields")),
            declared_filter_fields: declared,
            filter_fields,
            cfg,
        }
    }

    /// Quoted id column.
    pub fn qid(&self) -> String {
        quote_col(&self.id_col)
    }

    /// Geometry column with a table prefix (`"a."`, or `""`).
    pub fn geom(&self, prefix: &str) -> String {
        format!("{prefix}{}", self.qgeom)
    }

    /// Geometry column in EPSG:4326.
    pub fn geom_4326(&self, prefix: &str) -> String {
        geom_to_4326(&self.geom(prefix), self.srid)
    }

    /// `fields ∪ filter_fields` (without the id column).
    pub fn all_fields(&self) -> HashSet<String> {
        let mut all = self.declared_filter_fields.clone();
        all.extend(self.fields.iter().cloned());
        all
    }

    /// `layer.get("geometry_kind") or ""`, in lower case.
    pub fn geometry_kind(&self) -> String {
        self.cfg.get("geometry_kind").and_then(Value::as_str).unwrap_or("").to_lowercase()
    }
}

/// The filters argument (`args.get(key) or {}`) without the values that are
/// not filters: nulls (optional field without value) and objects (range
/// expressions, not supported). `None` when the argument is not an object.
pub fn filters_arg(args: &JsonMap, key: &str) -> Option<JsonMap> {
    match args.get(key) {
        Some(value) if truthy(value) => value.as_object().map(|filters| {
            filters
                .iter()
                .filter(|(_, v)| !v.is_null() && !v.is_object())
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        }),
        _ => Some(JsonMap::new()),
    }
}

/// Like [`filters_arg`], for the tools where Python raises on a non-object.
pub fn filters_arg_strict(args: &JsonMap, key: &str) -> Result<JsonMap> {
    filters_arg(args, key).ok_or_else(|| anyhow!("{key} must be an object"))
}

/// How a tool turns attribute filters into SQL: `{field: scalar}` is an
/// equality and `{field: [v1, v2]}` an IN.
#[derive(Debug, Clone, Copy)]
pub struct FilterSql<'a> {
    /// Table prefix of the columns (`"a."`, or `""`).
    pub prefix: &'a str,
    /// Error text for a field that is not filterable (followed by `: field`).
    pub not_allowed: &'a str,
    /// Numbers and booleans go as text: PostgreSQL casts a text literal to
    /// the type of the column, but not a number to varchar.
    pub stringify: bool,
    /// An empty list is no filter (otherwise it is an empty, invalid, IN).
    pub skip_empty_lists: bool,
}

impl<'a> FilterSql<'a> {
    pub fn new(prefix: &'a str, not_allowed: &'a str) -> FilterSql<'a> {
        FilterSql { prefix, not_allowed, stringify: true, skip_empty_lists: false }
    }

    /// Values are passed as they come.
    pub fn raw_values(mut self) -> Self {
        self.stringify = false;
        self
    }

    pub fn skipping_empty_lists(mut self) -> Self {
        self.skip_empty_lists = true;
        self
    }

    fn param(&self, value: &Value) -> P {
        match value {
            Value::Bool(_) | Value::Number(_) if self.stringify => P::Text(py_str(value)),
            other => P::from_json(other),
        }
    }

    /// Validates the fields against `allowed` and adds the conditions and
    /// their parameters. Returns the error text of the first field not allowed.
    pub fn apply(
        &self,
        filters: &JsonMap,
        allowed: &HashSet<String>,
        clauses: &mut Vec<String>,
        params: &mut Vec<P>,
    ) -> std::result::Result<(), String> {
        if let Some(key) = filters.keys().find(|key| !allowed.contains(*key)) {
            return Err(format!("{}: {key}", self.not_allowed));
        }
        for (key, value) in filters {
            let column = format!("{}{}", self.prefix, quote_col(key));
            match value {
                Value::Array(items) => {
                    if items.is_empty() && self.skip_empty_lists {
                        continue;
                    }
                    let placeholders = vec!["%s"; items.len()].join(", ");
                    clauses.push(format!("{column} IN ({placeholders})"));
                    params.extend(items.iter().map(|item| self.param(item)));
                }
                scalar => {
                    clauses.push(format!("{column} = %s"));
                    params.push(self.param(scalar));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(value: Value) -> JsonMap {
        value.as_object().cloned().unwrap()
    }

    #[test]
    fn python_float_repr() {
        for (value, text) in [
            (1.0, "1.0"),
            (1.5, "1.5"),
            (-0.25, "-0.25"),
            (0.0, "0.0"),
            (100.0, "100.0"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1e16, "1e+16"),
            (1.5e-7, "1.5e-07"),
            (123456789.125, "123456789.125"),
            (9999999999999998.0, "9999999999999998.0"),
        ] {
            assert_eq!(py_float_repr(value), text);
        }
        assert_eq!(py_str(&json!(7)), "7");
        assert_eq!(py_str(&json!(7.0)), "7.0");
        assert_eq!(py_str(&json!(true)), "True");
        assert_eq!(py_str(&json!("a")), "a");
    }

    #[test]
    fn python_round_is_half_even() {
        assert_eq!(py_round(0.5), 0);
        assert_eq!(py_round(1.5), 2);
        assert_eq!(py_round(2.5), 2);
        assert_eq!(py_round(8.89), 9);
        assert_eq!(py_round(-1.5), -2);
    }

    #[test]
    fn limits_and_flags_follow_python_semantics() {
        let a = args(json!({"limit": 9999, "zero": 0, "neg": -3, "text": "12", "flag": null, "f": 2.9}));
        assert_eq!(clamped(&a, "limit", 50, 1, 200), 200);
        assert_eq!(clamped(&a, "zero", 50, 1, 200), 50);
        assert_eq!(clamped(&a, "neg", 50, 1, 200), 1);
        assert_eq!(clamped(&a, "text", 50, 1, 200), 12);
        assert_eq!(clamped(&a, "f", 50, 1, 200), 2);
        assert_eq!(clamped(&a, "missing", 50, 1, 200), 50);
        // bool(args.get(k, True)): an explicit null is false, a missing key is the default.
        assert!(!bool_arg(&a, "flag", true));
        assert!(bool_arg(&a, "missing", true));
        assert_eq!(raw(&a, "missing"), Value::Null);
    }

    #[test]
    fn bbox_is_optional_but_must_be_complete() {
        assert_eq!(bbox_of(None).unwrap(), None);
        assert_eq!(bbox_of(Some(&json!({}))).unwrap(), None);
        let bbox = json!({"west": -6, "south": "37", "east": -5.5, "north": 38});
        assert_eq!(bbox_of(Some(&bbox)).unwrap(), Some([-6.0, 37.0, -5.5, 38.0]));
        assert!(bbox_of(Some(&json!({"west": -6}))).is_err());
        assert!(bbox_of(Some(&json!([1, 2, 3, 4]))).is_err());

        let (mut clauses, mut params) = (vec![], vec![]);
        push_bbox("\"g\"", 25830, [1.0, 2.0, 3.0, 4.0], &mut clauses, &mut params);
        assert_eq!(clauses, ["ST_Intersects(\"g\", ST_Transform(ST_MakeEnvelope(%s, %s, %s, %s, 4326), 25830))"]);
        assert_eq!(params.len(), 4);
    }

    #[test]
    fn filters_drop_nulls_and_objects() {
        let a = args(json!({
            "filters": {"a": 1, "b": null, "c": {"gt": 3}, "d": ["x"], "e": false},
            "empty": {}, "nothing": null, "bad": [1], "text": "x",
        }));
        let filters = filters_arg(&a, "filters").unwrap();
        assert_eq!(Value::Object(filters), json!({"a": 1, "d": ["x"], "e": false}));
        assert!(filters_arg(&a, "empty").unwrap().is_empty());
        assert!(filters_arg(&a, "nothing").unwrap().is_empty());
        assert!(filters_arg(&a, "missing").unwrap().is_empty());
        assert!(filters_arg(&a, "bad").is_none());
        assert!(filters_arg(&a, "text").is_none());
        assert!(filters_arg_strict(&a, "bad").is_err());
    }

    #[test]
    fn filters_become_sql() {
        let allowed: HashSet<String> = ["name", "n", "tags", "ok"].iter().map(|s| s.to_string()).collect();
        let filters = args(json!({"name": "a", "n": 5, "tags": ["x", 2, 1.5], "ok": true}));

        let (mut clauses, mut params) = (vec!["g IS NOT NULL".to_string()], vec![]);
        FilterSql::new("a.", "filter not allowed").apply(&filters, &allowed, &mut clauses, &mut params).unwrap();
        assert_eq!(
            clauses,
            ["g IS NOT NULL", "a.\"name\" = %s", "a.\"n\" = %s", "a.\"tags\" IN (%s, %s, %s)", "a.\"ok\" = %s"]
        );
        assert_eq!(
            params,
            vec![
                P::from("a"), P::from("5"), P::from("x"), P::from("2"), P::from("1.5"), P::from("True")
            ]
        );

        // Raw values keep their type.
        let (mut clauses, mut params) = (vec![], vec![]);
        FilterSql::new("", "x").raw_values().apply(&filters, &allowed, &mut clauses, &mut params).unwrap();
        assert_eq!(params[1], P::Int(5));
        assert_eq!(params[5], P::Bool(true));

        // Field not allowed: nothing is added.
        let (mut clauses, mut params) = (vec![], vec![]);
        let err = FilterSql::new("", "source filter not allowed")
            .apply(&args(json!({"name": "a", "secret": 1})), &allowed, &mut clauses, &mut params)
            .unwrap_err();
        assert_eq!(err, "source filter not allowed: secret");
        assert!(clauses.is_empty() && params.is_empty());
    }

    #[test]
    fn empty_lists() {
        let allowed: HashSet<String> = ["name".to_string()].into_iter().collect();
        let filters = args(json!({"name": []}));
        let (mut clauses, mut params) = (vec![], vec![]);
        FilterSql::new("", "x").skipping_empty_lists().apply(&filters, &allowed, &mut clauses, &mut params).unwrap();
        assert!(clauses.is_empty());
        FilterSql::new("", "x").apply(&filters, &allowed, &mut clauses, &mut params).unwrap();
        assert_eq!(clauses, ["\"name\" IN ()"]);
    }
}
