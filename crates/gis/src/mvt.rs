//! Vector tiles (MVT) of the GIS layers of an agent. Port of agents_gis/mvt.py.
//!
//! The server decides what is drawn and how, and the frontend only adds to
//! MapLibre what it receives:
//!
//! - "bridge": style contract. Per layer, the tile URL template and the
//!   MapLibre style layers already built (ids `ui-mvt-{layer}-{suffix}`).
//! - tile: `ST_AsMVT` over the table of the layer, clipped to the tile.
//!
//! The tile bounds are computed here in EPSG:3857 instead of with
//! ST_TileEnvelope: the GIS databases of the agents can be PostgreSQL 10 /
//! PostGIS 2.4, which do not have it.

use geoagents_common::gis::{get_layer_srid, layer_geom_col, layer_id_col, quote_col};
use geoagents_common::util::truthy;
use geoagents_common::{Ctx, Settings, P};
use serde_json::{json, Value};

use crate::support::py_str;

pub const MVT_EXTENT: i64 = 4096;
pub const MVT_BUFFER: i64 = 128;
pub const MVT_TILE_MAXZOOM: i64 = 24;

/// Half side of the world in Web Mercator (m).
const WEB_MERCATOR_HALF: f64 = 20037508.342789244;

/// Color by layer position.
const PALETTE: [&str; 10] = [
    "#6366f1", "#10b981", "#f59e0b", "#ef4444", "#3b82f6", "#8b5cf6", "#ec4899", "#14b8a6", "#f97316", "#84cc16",
];

/// Column names the tile uses for itself.
const RESERVED_COLUMNS: [&str; 2] = ["geom", "fid"];

/// Minimum zoom at which tiles are served (below it, a tile would be the whole table).
pub fn mvt_min_zoom(settings: &Settings) -> i64 {
    settings.gis_mvt_min_zoom
}

/// Maximum zoom with tiles of its own; beyond it the client reuses those of this level.
pub fn mvt_source_max_zoom(settings: &Settings) -> i64 {
    mvt_min_zoom(settings).max(settings.gis_mvt_max_zoom.min(MVT_TILE_MAXZOOM))
}

/// Maximum number of features per tile and layer (0 = no limit).
pub fn mvt_tile_max_features(settings: &Settings) -> i64 {
    settings.gis_mvt_tile_max_features
}

/// Maximum number of attributes per feature inside the tile.
pub fn mvt_max_fields(settings: &Settings) -> i64 {
    settings.gis_mvt_max_fields
}

// ── Tile geometry ──────────────────────────────────────────────────────────

pub fn tile_is_valid(z: i64, x: i64, y: i64) -> bool {
    if !(0..=MVT_TILE_MAXZOOM).contains(&z) {
        return false;
    }
    let n = 1i64 << z;
    (0..n).contains(&x) && (0..n).contains(&y)
}

/// (xmin, ymin, xmax, ymax) of the XYZ tile in EPSG:3857.
pub fn tile_bounds_3857(z: i64, x: i64, y: i64) -> (f64, f64, f64, f64) {
    let span = (2.0 * WEB_MERCATOR_HALF) / (1u64 << z.clamp(0, 62)) as f64;
    let xmin = -WEB_MERCATOR_HALF + x as f64 * span;
    let ymax = WEB_MERCATOR_HALF - y as f64 * span;
    (xmin, ymax - span, xmin + span, ymax)
}

/// Bounds widened by the MVT buffer, so symbols on the edge are not cut.
pub fn tile_query_bounds_3857(z: i64, x: i64, y: i64) -> (f64, f64, f64, f64) {
    let (xmin, ymin, xmax, ymax) = tile_bounds_3857(z, x, y);
    let margin = (xmax - xmin) * MVT_BUFFER as f64 / MVT_EXTENT as f64;
    (xmin - margin, ymin - margin, xmax + margin, ymax + margin)
}

// ── SQL ────────────────────────────────────────────────────────────────────

/// Attributes that travel in the tile. Only a few: the tile is for drawing
/// and identifying, not for downloading the table.
pub fn layer_mvt_fields(settings: &Settings, layer_cfg: &Value) -> Vec<String> {
    let id_col = layer_id_col(layer_cfg);
    let geom_col = layer_geom_col(layer_cfg);
    let max_fields = mvt_max_fields(settings);
    let mut out: Vec<String> = Vec::new();
    for field in layer_cfg.get("fields").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]) {
        let Some(field) = field.as_str().filter(|f| !f.is_empty()) else { continue };
        if field == id_col || field == geom_col || RESERVED_COLUMNS.contains(&field.to_lowercase().as_str()) {
            continue;
        }
        if field.contains('"') {
            continue;
        }
        out.push(field.to_string());
        if out.len() as i64 >= max_fields {
            break;
        }
    }
    out
}

/// SQL (with `%s` placeholders) and parameters that return the tile as one bytea.
pub fn build_tile_sql(ctx: &Ctx, layer_cfg: &Value, z: i64, x: i64, y: i64) -> (String, Vec<P>) {
    let settings = ctx.settings();
    let table = ctx.qualified_table(layer_cfg);
    let qgeom = format!("src.{}", quote_col(layer_geom_col(layer_cfg)));
    let qid = format!("src.{}", quote_col(layer_id_col(layer_cfg)));
    let srid = get_layer_srid(layer_cfg);

    // Attributes go as bounded text: ST_AsMVT of old PostGIS does not encode
    // every type, and a long text fattens each tile.
    let mut columns = vec![format!("{qid}::text AS fid")];
    for field in layer_mvt_fields(settings, layer_cfg) {
        let qfield = quote_col(&field);
        columns.push(format!("left(src.{qfield}::text, 200) AS {qfield}"));
    }

    let geom_3857 = if srid == 3857 { qgeom.clone() } else { format!("ST_Transform({qgeom}, 3857)") };
    // The filter compares in the native SRID of the layer, to use its GiST index.
    let query_geom = if srid == 3857 {
        "bounds.query_geom".to_string()
    } else {
        format!("ST_Transform(bounds.query_geom, {srid})")
    };

    let limit = mvt_tile_max_features(settings);
    let limit_sql = if limit > 0 { "LIMIT %s" } else { "" };

    let sql = format!(
        "WITH bounds AS ( \
            SELECT ST_MakeEnvelope(%s, %s, %s, %s, 3857) AS clip_geom, \
                   ST_MakeEnvelope(%s, %s, %s, %s, 3857) AS query_geom \
         ), \
         tile_features AS ( \
            SELECT {columns}, \
                   ST_AsMVTGeom({geom_3857}, bounds.clip_geom, {MVT_EXTENT}, {MVT_BUFFER}, true) AS geom \
            FROM {table} src, bounds \
            WHERE {qgeom} IS NOT NULL \
              AND {qgeom} && {query_geom} \
            {limit_sql} \
         ) \
         SELECT ST_AsMVT(tile_features, %s, {MVT_EXTENT}, 'geom') AS tile \
         FROM tile_features \
         WHERE geom IS NOT NULL",
        columns = columns.join(", "),
    );

    let clip = tile_bounds_3857(z, x, y);
    let query = tile_query_bounds_3857(z, x, y);
    let mut params: Vec<P> = [clip.0, clip.1, clip.2, clip.3, query.0, query.1, query.2, query.3]
        .into_iter()
        .map(P::Float)
        .collect();
    if limit > 0 {
        params.push(P::Int(limit));
    }
    params.push(P::Text(source_layer_name(layer_cfg)));
    (sql, params)
}

// ── Style contract ─────────────────────────────────────────────────────────

/// Name of the layer inside the tile: its name, else its table.
pub fn source_layer_name(layer_cfg: &Value) -> String {
    ["name", "table"]
        .iter()
        .filter_map(|key| layer_cfg.get(*key))
        .find(|value| truthy(value))
        .map(py_str)
        .unwrap_or_else(|| "layer".to_string())
}

pub fn style_layer_id(layer_name: &str, suffix: &str) -> String {
    format!("ui-mvt-{layer_name}-{suffix}")
}

/// Painting order: polygons below, lines in the middle, points on top.
fn kind_order(kind: &str) -> Option<i64> {
    match kind {
        "polygon" => Some(0),
        "line" => Some(1),
        "point" => Some(2),
        _ => None,
    }
}

/// Geometry kinds to draw. A generic GEOMETRY column can hold any, so the
/// three are emitted, each filtered by type.
fn style_kinds(layer_cfg: &Value) -> Vec<String> {
    let lower = |key: &str| {
        layer_cfg.get(key).filter(|v| truthy(v)).map(|v| py_str(v).to_lowercase()).unwrap_or_default()
    };
    let all = || vec!["polygon".to_string(), "line".to_string(), "point".to_string()];
    let geom_type = lower("geom_type");
    if geom_type == "geometry" || geom_type == "geometrycollection" {
        return all();
    }
    let kind = lower("geometry_kind");
    if kind_order(&kind).is_some() {
        return vec![kind];
    }
    all()
}

/// MapLibre style layers of a GIS layer, without `source` (the frontend sets
/// it). Line widths and radii are interpolated by zoom; polygons get a faint
/// fill and an outline.
pub fn build_style_layers(settings: &Settings, layer_cfg: &Value, color: &str, min_zoom: Option<i64>) -> Vec<Value> {
    let name = source_layer_name(layer_cfg);
    let minzoom = min_zoom.unwrap_or_else(|| mvt_min_zoom(settings));
    let kinds = style_kinds(layer_cfg);
    let mixed = kinds.len() > 1;
    let has = |kind: &str| kinds.iter().any(|k| k == kind);
    let mut layers: Vec<Value> = Vec::new();

    let mut push = |mut layer: Value, geometry_type: &str| {
        if mixed {
            layer["filter"] = json!(["==", ["geometry-type"], geometry_type]);
        }
        layers.push(layer);
    };

    if has("polygon") {
        push(
            json!({
                "source-layer": name, "minzoom": minzoom,
                "id": style_layer_id(&name, "fill"), "type": "fill",
                "paint": {"fill-color": color, "fill-opacity": 0.12},
            }),
            "Polygon",
        );
        push(
            json!({
                "source-layer": name, "minzoom": minzoom,
                "id": style_layer_id(&name, "outline"), "type": "line",
                "layout": {"line-join": "round"},
                "paint": {
                    "line-color": color, "line-opacity": 0.9,
                    "line-width": ["interpolate", ["linear"], ["zoom"], 13, 0.8, 18, 2, 21, 3],
                },
            }),
            "Polygon",
        );
    }

    if has("line") {
        push(
            json!({
                "source-layer": name, "minzoom": minzoom,
                "id": style_layer_id(&name, "line"), "type": "line",
                "layout": {"line-join": "round", "line-cap": "round"},
                "paint": {
                    "line-color": color, "line-opacity": 0.9,
                    "line-width": ["interpolate", ["linear"], ["zoom"], 13, 1, 15, 1.5, 18, 3, 21, 5],
                },
            }),
            "LineString",
        );
    }

    if has("point") {
        push(
            json!({
                "source-layer": name, "minzoom": minzoom,
                "id": style_layer_id(&name, "circle"), "type": "circle",
                "paint": {
                    "circle-color": color, "circle-opacity": 0.8,
                    "circle-radius": ["interpolate", ["linear"], ["zoom"], 13, 2.5, 15, 5, 18, 7],
                    "circle-stroke-color": ["step", ["zoom"], "#000000", 18, "#ffffff"],
                    "circle-stroke-opacity": ["step", ["zoom"], 0.6, 18, 1],
                    "circle-stroke-width": ["step", ["zoom"], 1, 18, 1.5],
                },
            }),
            "Point",
        );
    }

    layers
}

/// Percent-encoding of a URL path segment (`urllib.parse.quote(text, safe="")`).
fn url_quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// Render contract for the viewer: which layers there are, where their tiles
/// come from and with which style layers they are drawn, in painting order.
pub fn build_bridge(settings: &Settings, catalog: &[Value], agent_id: i64) -> Value {
    let mut entries: Vec<(i64, Value)> = Vec::new();
    for (index, layer_cfg) in catalog.iter().enumerate() {
        let name = source_layer_name(layer_cfg);
        if !layer_cfg.get("table").is_some_and(truthy) || name.contains('/') {
            continue;
        }
        let color = PALETTE[index % PALETTE.len()];
        let kinds = style_kinds(layer_cfg);
        let order = if kinds.len() == 1 { kind_order(&kinds[0]).unwrap_or(0) } else { 0 };
        entries.push((
            order,
            json!({
                "name": name,
                "geometry_kind": layer_cfg.get("geometry_kind").cloned().unwrap_or(Value::Null),
                "color": color,
                "source_layer": name,
                "tile_url_template": format!("/api/gis/tiles/{agent_id}/{}/{{z}}/{{x}}/{{y}}.mvt", url_quote(&name)),
                "style_layers": build_style_layers(settings, layer_cfg, color, None),
            }),
        ));
    }

    // Stable: layers of the same kind keep the order of the catalog.
    entries.sort_by_key(|(order, _)| *order);
    let layers: Vec<Value> = entries.into_iter().map(|(_, entry)| entry).collect();

    json!({
        "min_zoom": mvt_min_zoom(settings),
        // Maximum zoom at which tiles are requested; above it MapLibre scales those of this level.
        "max_zoom": mvt_source_max_zoom(settings),
        "layers": layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn tile_zero_covers_the_world() {
        let (xmin, ymin, xmax, ymax) = tile_bounds_3857(0, 0, 0);
        assert!(close(xmin, -WEB_MERCATOR_HALF) && close(ymin, -WEB_MERCATOR_HALF));
        assert!(close(xmax, WEB_MERCATOR_HALF) && close(ymax, WEB_MERCATOR_HALF));
    }

    #[test]
    fn y_axis_grows_southwards() {
        let north = tile_bounds_3857(1, 0, 0);
        let south = tile_bounds_3857(1, 0, 1);
        assert_eq!(north.1, 0.0);
        assert_eq!(south.3, 0.0);
    }

    #[test]
    fn query_bounds_add_the_mvt_buffer() {
        let (xmin, _, xmax, _) = tile_bounds_3857(14, 8000, 6000);
        let (qxmin, _, qxmax, _) = tile_query_bounds_3857(14, 8000, 6000);
        let margin = (xmax - xmin) * 128.0 / 4096.0;
        assert!(close(xmin - qxmin, margin));
        assert!(close(qxmax - xmax, margin));
    }

    #[test]
    fn tile_validity() {
        assert!(tile_is_valid(0, 0, 0));
        assert!(tile_is_valid(14, 16383, 16383));
        assert!(!tile_is_valid(14, 16384, 0));
        assert!(!tile_is_valid(25, 0, 0));
        assert!(!tile_is_valid(-1, 0, 0));
        assert!(!tile_is_valid(3, -1, 0));
    }

    #[test]
    fn url_segments_are_percent_encoded() {
        assert_eq!(url_quote("mvt_pts"), "mvt_pts");
        assert_eq!(url_quote("capa ñ?"), "capa%20%C3%B1%3F");
    }

    #[test]
    fn layer_name_falls_back_to_table() {
        assert_eq!(source_layer_name(&json!({"name": "a", "table": "t"})), "a");
        assert_eq!(source_layer_name(&json!({"name": "", "table": "t"})), "t");
        assert_eq!(source_layer_name(&json!({})), "layer");
    }
}
