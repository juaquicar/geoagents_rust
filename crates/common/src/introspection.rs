//! Export of the GIS layer catalog.

use serde_json::{json, Value};

use crate::ctx::Ctx;

/// Maximum number of fields included in the catalog sent to the planner.
const PLANNER_MAX_FIELDS: usize = 25;

fn compact(list: &[Value]) -> Vec<Value> {
    if list.len() <= PLANNER_MAX_FIELDS {
        return list.to_vec();
    }
    let mut out = list[..PLANNER_MAX_FIELDS].to_vec();
    out.push(Value::String(format!("...{}_more", list.len() - PLANNER_MAX_FIELDS)));
    out
}

/// Catalog entries for a list of raw layer configs.
pub fn export_layers(layers: &[Value], compact_for_planner: bool) -> Vec<Value> {
    layers
        .iter()
        .map(|layer| {
            let list = |key: &str| layer.get(key).and_then(Value::as_array).cloned().unwrap_or_default();
            let (mut fields, mut filter_fields) = (list("fields"), list("filter_fields"));
            if compact_for_planner {
                fields = compact(&fields);
                filter_fields = compact(&filter_fields);
            }
            let get = |key: &str| layer.get(key).cloned().unwrap_or(Value::Null);
            let text = |key: &str, default: &str| match layer.get(key) {
                Some(value) if !value.is_null() => value.clone(),
                _ => Value::String(default.to_string()),
            };
            let mut entry = json!({
                "name": text("name", ""),
                "table": text("table", ""),
                "geom_col": text("geom_col", "the_geom"),
                "id_col": text("id_col", "id"),
                "fields": fields,
                "filter_fields": filter_fields,
                "geometry_kind": get("geometry_kind"),
                "geom_family": get("geom_family"),
                "geometry_type": get("geometry_type"),
                "geometry_types": get("geometry_types"),
                "geom_type": get("geom_type"),
                "geom_types": get("geom_types"),
            });
            if let Some(values) = layer.get("field_values").filter(|v| crate::util::truthy(v)) {
                entry["field_values"] = values.clone();
            }
            entry
        })
        .collect()
}

/// Layer catalog of the context: the agent's, or the global one.
pub fn export_gis_layers_catalog(ctx: &Ctx, compact_for_planner: bool) -> Vec<Value> {
    export_layers(&ctx.gis_layers(), compact_for_planner)
}
