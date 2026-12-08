//! Integration tests of the GIS tools, the inspection and the vector tiles
//! against a real PostGIS (the database of the workspace `.env`). Without a
//! reachable database they are skipped.
//!
//! Every test works in a PostgreSQL schema of its own, dropped at the end.

use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use futures::FutureExt;
use geoagents_common::gis::{interpolate, quote_col, radius_bbox_prefilter};
use geoagents_common::models::Agent;
use geoagents_common::tools::call_tool;
use geoagents_common::{db, App, Ctx, Registry, Settings, ToolResult, P};
use geoagents_gis::{inspect, mvt};
use once_cell::sync::Lazy;
use serde_json::{json, Value};

// ── Harness ────────────────────────────────────────────────────────────────

static SETTINGS: Lazy<Option<Settings>> = Lazy::new(|| {
    if std::env::var_os("GEOAGENTS_BASE_DIR").is_none() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        std::env::set_var("GEOAGENTS_BASE_DIR", root);
    }
    if std::env::var_os("GEOAGENTS_DEBUG").is_none() && std::env::var_os("DJANGO_DEBUG").is_none() {
        std::env::set_var("GEOAGENTS_DEBUG", "true");
    }
    Settings::from_env().ok()
});

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_suffix() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    format!("{:x}_{:x}_{}", std::process::id(), nanos, COUNTER.fetch_add(1, Ordering::SeqCst))
}

/// A context over the test database and a schema to put fixtures in.
struct Fixture {
    ctx: Ctx,
    settings: Settings,
    schema: String,
}

impl Fixture {
    /// Runs one or several SQL statements read-write (GeoAgents own pool).
    async fn exec(&self, sql: &str) {
        sqlx::raw_sql(sql).execute(self.ctx.db()).await.unwrap_or_else(|err| panic!("{err}\n{sql}"));
    }

    /// A layer config over a table of the test schema.
    fn layer(&self, name: &str, table: &str, kind: &str, fields: &[&str]) -> Value {
        json!({
            "name": name, "table": table, "schema": self.schema,
            "geom_col": "the_geom", "id_col": "id",
            "fields": fields, "filter_fields": fields,
            "geometry_kind": kind, "srid": 4326,
        })
    }

    fn agent(&self, connections: Value, catalog: Value) -> Agent {
        Agent {
            id: 900_000_000 + COUNTER.fetch_add(1, Ordering::SeqCst) as i64,
            name: format!("gis-test-{}", self.schema),
            owner_id: None,
            system_prompt: String::new(),
            is_active: true,
            profile: "investigate".to_string(),
            llm_model: String::new(),
            created_at: chrono::Utc::now(),
            tool_allowlist: json!([]),
            gis_db_connections: connections,
            gis_layers_catalog: catalog,
            gis_catalog_updated_at: None,
        }
    }

    /// Context of an agent without connections of its own (its layers are
    /// read from GeoAgents own database) and the given catalog.
    fn with_layers(&self, catalog: Value) -> Ctx {
        self.ctx.with_agent(Arc::new(self.agent(json!([]), catalog)))
    }

    /// A `gis_db_connections` entry that points to the test database.
    fn conn_cfg(&self, extra: Value) -> Value {
        let db = &self.settings.db;
        let mut cfg = json!({
            "alias": "main", "host": db.host, "port": db.port, "db_name": db.name,
            "user": db.user, "password": db.password, "sslmode": db.sslmode,
        });
        for (key, value) in extra.as_object().into_iter().flatten() {
            cfg[key.as_str()] = value.clone();
        }
        cfg
    }
}

/// Runs `body` with a fixture and drops its schema afterwards, also when the
/// test fails. Returns without running it when there is no database.
async fn with_fixture<F, Fut>(tweak: impl FnOnce(&mut Settings), body: F)
where
    F: FnOnce(Arc<Fixture>) -> Fut,
    Fut: std::future::Future<Output = ()>,
{
    let Some(mut settings) = SETTINGS.clone() else {
        eprintln!("skipped: settings could not be loaded");
        return;
    };
    tweak(&mut settings);
    let Ok(pool) = db::connect(&settings.db).await else {
        eprintln!("skipped: no database");
        return;
    };
    let mut registry = Registry::new();
    geoagents_gis::register_all(&mut registry);
    let ctx = Ctx::new(App::new(settings.clone(), pool, registry));

    let schema = format!("t_gis_{}", unique_suffix());
    let fixture = Arc::new(Fixture { ctx, settings, schema: schema.clone() });
    fixture.exec(&format!("CREATE SCHEMA {schema}")).await;

    let outcome = AssertUnwindSafe(body(fixture.clone())).catch_unwind().await;
    fixture.exec(&format!("DROP SCHEMA IF EXISTS {schema} CASCADE")).await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
}

async fn run(ctx: &Ctx, tool: &str, args: Value) -> ToolResult {
    call_tool(ctx, tool, &args, 0.0).await
}

/// Runs a tool that must succeed and returns its data.
async fn ok(ctx: &Ctx, tool: &str, args: Value) -> Value {
    let result = run(ctx, tool, args).await;
    assert!(result.ok, "{tool} failed: {}", result.error);
    result.data
}

/// Runs a tool that must fail and returns its error.
async fn err(ctx: &Ctx, tool: &str, args: Value) -> String {
    let result = run(ctx, tool, args).await;
    assert!(!result.ok, "{tool} should have failed: {}", result.data);
    result.error
}

fn column(items: &Value, key: &str) -> Vec<Value> {
    items.as_array().expect("array of rows").iter().map(|item| item[key].clone()).collect()
}

/// A context that never connects (for what only builds SQL).
fn offline_ctx(settings: Settings) -> Ctx {
    let pool = sqlx::postgres::PgPoolOptions::new().connect_lazy_with(db::connect_options(&settings.db));
    Ctx::new(App::new(settings, pool, Registry::new()))
}

fn keys(value: &Value) -> Vec<&str> {
    value.as_object().expect("object").keys().map(String::as_str).collect()
}

// ── Fixtures: zones, points and lines around (-6.0, 37.0) ──────────────────

/// Zones of ~89 x 111 m; the park overlaps the eastern 40 % of zona_res.
/// The "lejos" (far) zone, point and line are around lon -5.99.
async fn create_filter_fixtures(fx: &Fixture) -> Value {
    let s = &fx.schema;
    fx.exec(&format!(
        "CREATE TABLE {s}.zones (id integer PRIMARY KEY, name varchar(50), category varchar(50),
             the_geom geometry(Polygon, 4326) NOT NULL);
         INSERT INTO {s}.zones VALUES
           (1, 'zona_res', 'residential', ST_MakeEnvelope(-6.001, 37.0, -6.0, 37.001, 4326)),
           (2, 'zona_com', 'commercial', ST_MakeEnvelope(-5.999, 37.0, -5.998, 37.001, 4326)),
           (3, 'zona_res_lejos', 'residential', ST_MakeEnvelope(-5.991, 37.0, -5.990, 37.001, 4326)),
           (4, 'zona_parque', 'park', ST_MakeEnvelope(-6.0004, 37.0, -6.0, 37.001, 4326));
         CREATE TABLE {s}.points (id integer PRIMARY KEY, name varchar(50), category varchar(50),
             the_geom geometry(Point, 4326) NOT NULL);
         INSERT INTO {s}.points VALUES
           (1, 'cto_en_res', 'cto', ST_GeomFromText('POINT(-6.0005 37.0005)', 4326)),
           (2, 'cto_en_com', 'cto', ST_GeomFromText('POINT(-5.9985 37.0005)', 4326)),
           (3, 'ont_en_res', 'ont', ST_GeomFromText('POINT(-6.0006 37.0006)', 4326)),
           (4, 'cto_fuera', 'cto', ST_GeomFromText('POINT(-5.9905 37.0005)', 4326));
         CREATE TABLE {s}.lines (id integer PRIMARY KEY, name varchar(50), category varchar(50),
             the_geom geometry(LineString, 4326) NOT NULL);
         INSERT INTO {s}.lines VALUES
           (1, 'trunk_a', 'trunk', ST_GeomFromText('LINESTRING(-6.002 37.0005, -5.997 37.0005)', 4326)),
           (2, 'drop_a', 'drop', ST_GeomFromText('LINESTRING(-6.0007 36.9995, -6.0007 37.0015)', 4326)),
           (3, 'trunk_lejos', 'trunk', ST_GeomFromText('LINESTRING(-5.992 37.0005, -5.989 37.0005)', 4326));"
    ))
    .await;
    json!([
        fx.layer("fp_points", "points", "point", &["name", "category"]),
        fx.layer("fp_lines", "lines", "line", &["name", "category"]),
        fx.layer("fp_zones", "zones", "polygon", &["name", "category"]),
    ])
}

/// Leaves out the "far" zone, point and line.
fn near_bbox() -> Value {
    json!({"west": -6.005, "south": 36.995, "east": -5.995, "north": 37.005})
}

// ── spatial.query_layer ────────────────────────────────────────────────────

#[tokio::test]
async fn query_layer_filters_and_pages() {
    with_fixture(|_| {}, |fx| async move {
        let ctx = fx.with_layers(create_filter_fixtures(&fx).await);

        // Without bbox: the whole layer, with the result contract in order.
        let data = ok(&ctx, "spatial.query_layer", json!({"layer": "fp_points"})).await;
        assert_eq!(
            keys(&data),
            vec![
                "layer", "bbox", "filters", "limit", "offset", "count_total", "items", "include_geom",
                "simplify_meters", "random_sample"
            ]
        );
        assert_eq!(data["count_total"], 4);
        assert_eq!(data["bbox"], Value::Null);
        assert_eq!((&data["limit"], &data["offset"]), (&json!(50), &json!(0)));
        assert_eq!(data["simplify_meters"].to_string(), "0.0");
        assert_eq!(
            keys(&data["items"][0]),
            vec!["id", "name", "category", "lon", "lat", "geom_type", "geom_dim", "length_m", "area_m2"]
        );
        let first = &data["items"][0];
        assert_eq!((&first["geom_type"], &first["geom_dim"]), (&json!("POINT"), &json!(0)));

        // bbox + scalar filter.
        let data = ok(
            &ctx,
            "spatial.query_layer",
            json!({"layer": "fp_points", "bbox": near_bbox(), "filters": {"category": "cto"}}),
        )
        .await;
        assert_eq!(data["count_total"], 2);
        assert_eq!(data["bbox"], json!({"west": -6.005, "south": 36.995, "east": -5.995, "north": 37.005}));
        assert_eq!(data["filters"], json!({"category": "cto"}));

        // A list is an IN; numbers compare against the integer id and against
        // text columns alike (they travel as text).
        let data = ok(
            &ctx,
            "spatial.query_layer",
            json!({"layer": "fp_points", "filters": {"id": [1, 3, 99], "category": ["cto", "ont"]}}),
        )
        .await;
        assert_eq!(column(&data["items"], "name"), vec!["cto_en_res", "ont_en_res"]);
        let data = ok(&ctx, "spatial.query_layer", json!({"layer": "fp_points", "filters": {"id": 2}})).await;
        assert_eq!(column(&data["items"], "name"), vec!["cto_en_com"]);

        // "fields", null, boolean and object values are ignored; an empty list is no filter.
        let data = ok(
            &ctx,
            "spatial.query_layer",
            json!({"layer": "fp_points", "filters": {
                "fields": ["name"], "name": null, "category": {"gt": 1}, "id": true, "secret": null,
            }}),
        )
        .await;
        assert_eq!((&data["count_total"], &data["filters"]), (&json!(4), &json!({})));
        let data =
            ok(&ctx, "spatial.query_layer", json!({"layer": "fp_points", "filters": {"category": []}})).await;
        assert_eq!(data["count_total"], 4);

        // Paging: count_total is the total, items the page.
        let data =
            ok(&ctx, "spatial.query_layer", json!({"layer": "fp_points", "limit": 1, "offset": 9999})).await;
        assert_eq!((&data["count_total"], &data["items"]), (&json!(4), &json!([])));
        let data = ok(&ctx, "spatial.query_layer", json!({"layer": "fp_points", "limit": 9999})).await;
        assert_eq!(data["limit"], 200);

        // Geometry, plain and simplified.
        let data = ok(
            &ctx,
            "spatial.query_layer",
            json!({"layer": "fp_lines", "filters": {"name": "trunk_a"}, "include_geom": true}),
        )
        .await;
        let item = &data["items"][0];
        assert!(item["geom_geojson"].as_str().unwrap().contains("LineString"));
        assert!(item["length_m"].as_f64().unwrap() > 400.0);
        let data = ok(
            &ctx,
            "spatial.query_layer",
            json!({"layer": "fp_zones", "bbox": near_bbox(), "filters": {"category": "park"},
                   "include_geom": true, "simplify_meters": 500}),
        )
        .await;
        assert_eq!(data["simplify_meters"].to_string(), "50.0");
        assert!(data["items"][0]["geom_geojson"].as_str().unwrap().contains("Polygon"));
        assert!(data["items"][0]["area_m2"].as_f64().unwrap() > 1000.0);

        // Failures.
        assert_eq!(err(&ctx, "spatial.query_layer", json!({"layer": "nope"})).await, "Unknown layer: nope");
        assert_eq!(err(&ctx, "spatial.query_layer", json!({"layer": "  "})).await, "layer is required");
        assert_eq!(err(&ctx, "spatial.query_layer", json!({})).await, "missing required field: layer");
        assert_eq!(
            err(&ctx, "spatial.query_layer", json!({"layer": "fp_points", "filters": {"secret": "x"}})).await,
            "filter not allowed: secret"
        );
        assert_eq!(
            err(&ctx, "spatial.query_layer", json!({"layer": "fp_points", "filters": {"name": [["a"]]}})).await,
            "filter list values for 'name' must be scalars"
        );
        assert_eq!(
            err(&ctx, "spatial.query_layer", json!({"layer": "fp_points", "bbox": {"west": 1}})).await,
            "'south'"
        );
    })
    .await;
}

// ── spatial.intersects (parameter order with bbox + filters on both layers) ─

#[tokio::test]
async fn intersects_with_bbox_and_both_filters() {
    with_fixture(|_| {}, |fx| async move {
        let ctx = fx.with_layers(create_filter_fixtures(&fx).await);
        let args = json!({
            "source_layer": "fp_lines", "target_layer": "fp_zones", "bbox": near_bbox(),
            "source_filters": {"category": "trunk"}, "target_filters": {"category": "residential"},
        });

        // The filters are text and the bbox numeric: a wrong parameter order
        // fails in PostgreSQL or returns something else.
        for extra in [json!({}), json!({"include_geom": true, "simplify_meters": 1})] {
            let mut call = args.clone();
            for (key, value) in extra.as_object().unwrap() {
                call[key.as_str()] = value.clone();
            }
            let data = ok(&ctx, "spatial.intersects", call).await;
            assert_eq!(data["count_total"], 1);
            let item = &data["items"][0];
            assert_eq!((&item["source_id"], &item["target_id"]), (&json!(1), &json!(1)));
            assert_eq!((&item["source_name"], &item["target_category"]), (&json!("trunk_a"), &json!("residential")));
            // trunk_a crosses zona_res from side to side: 0.001° ≈ 89 m
            let length = item["intersection_length_m"].as_f64().unwrap();
            assert!(85.0 < length && length < 93.0, "{item}");
            assert_eq!(item["intersection_geom_type"], "LINESTRING");
            if extra.get("include_geom").is_some() {
                assert!(item["intersection_geojson"].as_str().unwrap().contains("LineString"));
            } else {
                assert!(item.get("intersection_geojson").is_none());
            }
        }

        let data = ok(
            &ctx,
            "spatial.intersects",
            json!({"source_layer": "fp_points", "target_layer": "fp_zones", "bbox": near_bbox()}),
        )
        .await;
        assert_eq!(
            keys(&data),
            vec![
                "source_layer", "target_layer", "bbox", "source_filters", "target_filters", "limit", "offset",
                "count_total", "items", "include_geom", "simplify_meters"
            ]
        );
        // cto_en_res and ont_en_res in zona_res, cto_en_com in zona_com.
        assert_eq!(data["count_total"], 3);

        let e = err(
            &ctx,
            "spatial.intersects",
            json!({"source_layer": "fp_lines", "target_layer": "nope", "bbox": near_bbox()}),
        )
        .await;
        assert_eq!(e, "Unknown target_layer: nope");
        let e = err(
            &ctx,
            "spatial.intersects",
            json!({"source_layer": "fp_lines", "target_layer": "fp_zones", "bbox": near_bbox(),
                   "target_filters": {"secret": 1}}),
        )
        .await;
        assert_eq!(e, "target filter not allowed: secret");
        let e = err(
            &ctx,
            "spatial.intersects",
            json!({"source_layer": "fp_lines", "target_layer": "fp_zones", "bbox": near_bbox(),
                   "source_filters": {"category": ["trunk"]}}),
        )
        .await;
        assert_eq!(e, "source filter value for 'category' must be a scalar");
    })
    .await;
}

// ── spatial.summary and spatial.context_pack ───────────────────────────────

#[tokio::test]
async fn summary_and_context_pack() {
    with_fixture(|_| {}, |fx| async move {
        let ctx = fx.with_layers(create_filter_fixtures(&fx).await);

        let data = ok(&ctx, "spatial.summary", json!({"bbox": near_bbox(), "zoom": 16})).await;
        assert_eq!(
            keys(&data),
            vec!["bbox", "zoom", "per_layer_limit", "random_sample", "include_geom", "simplify_meters", "layers"]
        );
        assert_eq!((&data["zoom"], &data["per_layer_limit"]), (&json!(16), &json!(10)));
        // Layers in catalog order, with what falls inside the bbox.
        assert_eq!(column(&data["layers"], "name"), vec!["fp_points", "fp_lines", "fp_zones"]);
        assert_eq!(column(&data["layers"], "count"), vec![3, 2, 3]);
        let points = &data["layers"][0];
        assert_eq!(points["table"], format!("\"{}\".\"points\"", fx.schema));
        assert_eq!(points["geom_types"], json!([{"geom_type": "POINT", "n": 3}]));
        assert_eq!(points["samples"].as_array().unwrap().len(), 3);
        assert!(points["samples"][0].get("geom_geojson").is_none());

        // Only the layers asked for, with a limited sample and geometry.
        let data = ok(
            &ctx,
            "spatial.summary",
            json!({"bbox": near_bbox(), "layers": ["fp_zones"], "per_layer_limit": 1,
                   "include_geom": true, "simplify_meters": 2, "random_sample": true}),
        )
        .await;
        assert_eq!(column(&data["layers"], "name"), vec!["fp_zones"]);
        let zones = &data["layers"][0];
        assert_eq!((&zones["count"], zones["samples"].as_array().unwrap().len()), (&json!(3), 1));
        assert!(zones["samples"][0]["geom_geojson"].as_str().unwrap().contains("Polygon"));
        assert!(zones["samples"][0]["area_m2"].as_f64().unwrap() > 0.0);

        assert_eq!(
            err(&ctx, "spatial.summary", json!({"bbox": near_bbox(), "layers": ["nope"]})).await,
            "No matching layers (check args.layers)"
        );
        assert_eq!(
            err(&fx.with_layers(json!([])), "spatial.summary", json!({"bbox": near_bbox()})).await,
            "No hay capas GIS configuradas para este agente"
        );

        // Context pack: layers by relevance, highlights and sub-requests.
        let data = ok(
            &ctx,
            "spatial.context_pack",
            json!({
                "bbox": near_bbox(), "zoom": 17, "include_geom": true,
                "nearby": [
                    {"layer": "fp_points", "point": {"lon": -6.0005, "lat": 37.0005}, "radius_m": 30},
                    {"layer": "nope", "point": {"lon": -6.0, "lat": 37.0}, "radius_m": 30},
                ],
                "intersections": [{"source_layer": "fp_lines", "target_layer": "fp_zones"}],
            }),
        )
        .await;
        assert_eq!(
            keys(&data),
            vec!["bbox", "zoom", "profile", "executive_summary", "highlights", "layers", "nearby", "intersections"]
        );
        assert_eq!(data["profile"], "compact");
        // Ties on count keep the catalog order (points before zones).
        assert_eq!(column(&data["layers"], "name"), vec!["fp_points", "fp_zones", "fp_lines"]);
        assert_eq!(
            data["executive_summary"],
            json!({
                "total_layers_consulted": 3, "non_empty_layers": 3, "total_features_detected": 8,
                "top_layers": [
                    {"name": "fp_points", "count": 3}, {"name": "fp_zones", "count": 3},
                    {"name": "fp_lines", "count": 2},
                ],
            })
        );
        assert_eq!(
            data["highlights"],
            json!([
                "Se han detectado 3 capas con elementos dentro del bbox.",
                "La capa con mayor presencia es 'fp_points' con 3 elementos.",
                "fp_points: predominan geometrías POINT (3).",
                "fp_zones: predominan geometrías POLYGON (3).",
                "fp_lines: predominan geometrías LINESTRING (2).",
            ])
        );
        // The compact profile samples 5 per layer and never carries geometry.
        assert!(data["layers"][0]["samples"][0].get("geom_geojson").is_none());

        let nearby = data["nearby"].as_array().unwrap();
        assert_eq!(nearby.len(), 2);
        assert_eq!(nearby[0]["ok"], true);
        assert_eq!(
            nearby[0]["request"],
            json!({"layer": "fp_points", "point": {"lon": -6.0005, "lat": 37.0005}, "radius_m": 30,
                   "limit": 5, "include_geom": false, "simplify_meters": 0.0})
        );
        assert_eq!(column(&nearby[0]["data"]["items"], "name"), vec!["cto_en_res", "ont_en_res"]);
        assert_eq!(
            (&nearby[1]["ok"], &nearby[1]["data"], &nearby[1]["error"]),
            (&json!(false), &json!({}), &json!("Unknown layer: nope"))
        );
        // The intersection request inherits the bbox of the pack.
        let inter = &data["intersections"][0];
        assert_eq!((&inter["ok"], &inter["request"]["bbox"]), (&json!(true), &near_bbox()));
        assert_eq!(inter["data"]["count_total"], 4);

        // Rich profile: random samples of 10, with geometry when asked.
        let data = ok(
            &ctx,
            "spatial.context_pack",
            json!({"bbox": near_bbox(), "profile": " RICH ", "include_geom": true, "layers": ["fp_lines"]}),
        )
        .await;
        assert_eq!(data["profile"], "rich");
        assert!(data["layers"][0]["samples"][0]["geom_geojson"].as_str().unwrap().contains("LineString"));
        let sample_keys = keys(&data["layers"][0]["samples"][0]);
        assert_eq!(sample_keys.last(), Some(&"geom_geojson"));

        // Nothing in the bbox.
        let empty = json!({"west": 10.0, "south": 10.0, "east": 10.1, "north": 10.1});
        let data = ok(&ctx, "spatial.context_pack", json!({"bbox": empty})).await;
        assert_eq!(
            data["highlights"],
            json!(["No se han encontrado elementos en las capas consultadas dentro del bbox."])
        );
        assert_eq!(data["executive_summary"]["total_features_detected"], 0);
    })
    .await;
}

// ── spatial.nearby ─────────────────────────────────────────────────────────

const LON: f64 = -3.7038;
const LAT: f64 = 40.4168;

#[tokio::test]
async fn nearby_matches_an_exact_scan_with_the_box_prefilter() {
    with_fixture(|_| {}, |fx| async move {
        let s = &fx.schema;
        // A 41 x 41 grid of points, about ±9 km around the centre, in 4326
        // and in UTM (EPSG:25830).
        fx.exec(&format!(
            "CREATE TABLE {s}.pts (id serial PRIMARY KEY, name text, the_geom geometry(Point, 4326));
             INSERT INTO {s}.pts (name, the_geom)
               SELECT 'p' || i || '_' || j, ST_SetSRID(ST_MakePoint({LON} + i * 0.005, {LAT} + j * 0.004), 4326)
               FROM generate_series(-20, 20) i, generate_series(-20, 20) j;
             CREATE INDEX ON {s}.pts USING gist (the_geom);
             CREATE TABLE {s}.pts_utm AS
               SELECT id AS gid, name, ST_Transform(the_geom, 25830)::geometry(Point, 25830) AS geom FROM {s}.pts;
             CREATE INDEX ON {s}.pts_utm USING gist (geom);
             ANALYZE {s}.pts;
             ANALYZE {s}.pts_utm;"
        ))
        .await;
        let pts = fx.layer("opt_pts", "pts", "point", &["name"]);
        let pts_utm = json!({
            "name": "opt_pts_utm", "table": "pts_utm", "schema": s, "geom_col": "geom", "id_col": "gid",
            "fields": ["name"], "filter_fields": ["name"], "geometry_kind": "point", "srid": 25830,
        });
        let ctx = fx.with_layers(json!([pts, pts_utm]));

        // The prefilter must not change the result: compare with an exact
        // geodesic scan of the table.
        let off_center = (LON + 0.0123, LAT - 0.0077);
        let mut partial = 0;
        for (layer, geom4326) in [("opt_pts", "the_geom"), ("opt_pts_utm", "ST_Transform(geom, 4326)")] {
            let table = if layer == "opt_pts" { "pts" } else { "pts_utm" };
            for radius_m in [30.0, 450.0, 2000.0, 7500.0, 50_000.0] {
                for (lon, lat) in [(LON, LAT), off_center] {
                    let data = ok(
                        &ctx,
                        "spatial.nearby",
                        json!({"layer": layer, "point": {"lon": lon, "lat": lat}, "radius_m": radius_m,
                               "limit": 5000}),
                    )
                    .await;
                    let expected: i32 = sqlx::query_scalar(&format!(
                        "SELECT count(*)::int FROM {s}.{table} WHERE ST_DWithin({geom4326}::geography, \
                         ST_SetSRID(ST_MakePoint({lon}, {lat}), 4326)::geography, {radius_m})"
                    ))
                    .fetch_one(ctx.db())
                    .await
                    .unwrap();
                    assert_eq!(data["count_total"], expected, "{layer} r={radius_m} at {lon},{lat}");
                    assert_eq!(data["limit"], 200);
                    let distances: Vec<f64> =
                        column(&data["items"], "distance_m").iter().map(|d| d.as_f64().unwrap()).collect();
                    assert_eq!(distances.len() as i32, expected.min(200));
                    assert!(distances.windows(2).all(|w| w[0] <= w[1]), "sorted by distance");
                    assert!(distances.iter().all(|d| *d <= radius_m));
                    if expected > 0 && expected < 41 * 41 {
                        partial += 1;
                    }
                }
            }
        }
        // The case is not trivial: there are radii with points inside and outside.
        assert!(partial >= 10, "{partial}");

        // The prefilter lets the planner use the spatial index.
        for (table, geom_col, srid) in [("pts", "the_geom", 4326), ("pts_utm", "geom", 25830)] {
            let (sql, params) = radius_bbox_prefilter(&quote_col(geom_col), srid, LON, LAT, 300.0);
            let explain = interpolate(&format!("EXPLAIN SELECT 1 FROM {s}.{table} WHERE {sql}"), &params).unwrap();
            let plan: Vec<String> = sqlx::query_scalar(&explain).fetch_all(ctx.db()).await.unwrap();
            let plan = plan.join("\n");
            assert!(plan.contains("Index") && !plan.contains("Seq Scan"), "{plan}");
        }

        // Contract, filters and failures.
        let data = ok(
            &ctx,
            "spatial.nearby",
            json!({"layer": "opt_pts", "point": {"lon": LON, "lat": LAT}, "radius_m": 1000,
                   "filters": {"name": "p0_0"}, "include_geom": true, "limit": 3}),
        )
        .await;
        assert_eq!(
            keys(&data),
            vec![
                "layer", "point", "radius_m", "filters", "limit", "offset", "count_total", "items", "include_geom",
                "simplify_meters"
            ]
        );
        assert_eq!(data["count_total"], 1);
        assert_eq!(data["radius_m"].to_string(), "1000.0");
        let item = &data["items"][0];
        assert_eq!(
            keys(item),
            vec![
                "id", "name", "lon", "lat", "geom_type", "geom_dim", "length_m", "area_m2", "distance_m",
                "geom_geojson"
            ]
        );
        assert!(item["distance_m"].as_f64().unwrap() < 0.01);
        assert!(item["geom_geojson"].as_str().unwrap().contains("Point"));

        // The radius is capped at 50 km.
        let data = ok(
            &ctx,
            "spatial.nearby",
            json!({"layer": "opt_pts", "point": {"lon": LON, "lat": LAT}, "radius_m": 9e9}),
        )
        .await;
        assert_eq!(data["radius_m"].to_string(), "50000.0");

        let point = json!({"lon": LON, "lat": LAT});
        assert_eq!(
            err(&ctx, "spatial.nearby", json!({"layer": "opt_pts", "point": point, "radius_m": 5,
                                                "filters": {"id": 1}})).await,
            "filter not allowed: id"
        );
        assert_eq!(
            err(&ctx, "spatial.nearby", json!({"layer": "opt_pts", "point": point, "radius_m": 5,
                                                "filters": {"name": ["a"]}})).await,
            "filter value for 'name' must be a scalar"
        );
        assert_eq!(
            err(&ctx, "spatial.nearby", json!({"layer": "nope", "point": point, "radius_m": 5})).await,
            "Unknown layer: nope"
        );
        assert_eq!(
            err(&ctx, "spatial.nearby", json!({"layer": "opt_pts", "point": {"lon": LON}, "radius_m": 5})).await,
            "float() argument must be a string or a real number, not 'NoneType'"
        );
    })
    .await;
}

// ── spatial.aggregate ──────────────────────────────────────────────────────

#[tokio::test]
async fn aggregate_groups_and_validates() {
    with_fixture(|_| {}, |fx| async move {
        let s = &fx.schema;
        fx.exec(&format!(
            "CREATE TABLE {s}.spans (id integer PRIMARY KEY, category_n varchar(50), type_name varchar(50),
                 measured_l float, ducts integer, the_geom geometry(LineString, 4326) NOT NULL);
             INSERT INTO {s}.spans VALUES
               (1, 'Underground', 'Duct', 100.0, 2, ST_GeomFromText('LINESTRING(-6.0 37.0, -6.0 37.001)', 4326)),
               (2, 'Underground', 'Duct', 120.0, 4, ST_GeomFromText('LINESTRING(-6.0 37.001, -6.0 37.002)', 4326)),
               (3, 'Aerial', 'Cable', 80.0, 1, ST_GeomFromText('LINESTRING(-6.0 37.002, -6.0 37.003)', 4326)),
               (4, 'Underground', 'Pipe', 90.0, 3, ST_GeomFromText('LINESTRING(-6.0 37.0, -6.0 37.003)', 4326));"
        ))
        .await;
        let fields = ["category_n", "type_name", "measured_l", "ducts"];
        let mut layer = fx.layer("agg_spans", "spans", "line", &fields);
        layer["filter_fields"] = json!(["category_n", "type_name", "ducts"]);
        let ctx = fx.with_layers(json!([layer]));
        let bbox = json!({"west": -6.001, "south": 36.999, "east": -5.999, "north": 37.004});

        // Count by category.
        let data =
            ok(&ctx, "spatial.aggregate", json!({"layer": "agg_spans", "group_by": ["category_n"], "bbox": bbox}))
                .await;
        assert_eq!(
            keys(&data),
            vec!["layer", "group_by", "aggs", "bbox", "filters", "total_groups", "groups", "limit", "order_by"]
        );
        assert_eq!(
            data["groups"],
            json!([{"category_n": "Underground", "count": 3}, {"category_n": "Aerial", "count": 1}])
        );
        assert_eq!((&data["total_groups"], &data["order_by"]), (&json!(2), &json!("count_desc")));
        assert_eq!(data["bbox"], bbox);

        // Two fields.
        let data = ok(
            &ctx,
            "spatial.aggregate",
            json!({"layer": "agg_spans", "group_by": ["category_n", "type_name"], "order_by": "group_asc"}),
        )
        .await;
        assert_eq!(data["total_groups"], 3);
        assert_eq!(column(&data["groups"], "type_name"), vec!["Cable", "Duct", "Pipe"]);
        assert_eq!(data["bbox"], Value::Null);

        // Aggregations: a named sum, and the default alias `<func>_<field>`.
        // SUM of an integer comes back as an integer, AVG as a float.
        let data = ok(
            &ctx,
            "spatial.aggregate",
            json!({"layer": "agg_spans", "group_by": ["category_n"], "aggs": [
                {"field": "measured_l", "func": "SUM", "alias": "total_m"},
                {"field": "measured_l", "func": "max"},
                {"field": "ducts", "func": "sum"},
                {"field": "ducts", "func": "avg"},
            ]}),
        )
        .await;
        assert_eq!(
            data["aggs"],
            json!([
                {"field": "measured_l", "func": "sum", "alias": "total_m"},
                {"field": "measured_l", "func": "max", "alias": "max_measured_l"},
                {"field": "ducts", "func": "sum", "alias": "sum_ducts"},
                {"field": "ducts", "func": "avg", "alias": "avg_ducts"},
            ])
        );
        assert_eq!(
            data["groups"],
            json!([
                {"category_n": "Underground", "count": 3, "total_m": 310.0, "max_measured_l": 120.0,
                 "sum_ducts": 9, "avg_ducts": 3.0},
                {"category_n": "Aerial", "count": 1, "total_m": 80.0, "max_measured_l": 80.0,
                 "sum_ducts": 1, "avg_ducts": 1.0},
            ])
        );

        // Filters, scalar and list (numbers travel as text), order and limit.
        let data = ok(
            &ctx,
            "spatial.aggregate",
            json!({"layer": "agg_spans", "group_by": ["type_name"], "filters": {"category_n": "Aerial"}}),
        )
        .await;
        assert_eq!(data["groups"], json!([{"type_name": "Cable", "count": 1}]));
        let data = ok(
            &ctx,
            "spatial.aggregate",
            json!({"layer": "agg_spans", "group_by": ["category_n"], "order_by": "count_asc", "limit": 9999,
                   "filters": {"id": [1, 3], "ducts": 1, "type_name": null}}),
        )
        .await;
        assert_eq!(data["groups"], json!([{"category_n": "Aerial", "count": 1}]));
        assert_eq!((&data["limit"], &data["filters"]), (&json!(200), &json!({"id": [1, 3], "ducts": 1})));

        // Validation.
        let fail = |args: Value| {
            let ctx = ctx.clone();
            async move { err(&ctx, "spatial.aggregate", args).await }
        };
        assert_eq!(fail(json!({"layer": "nope", "group_by": ["category_n"]})).await, "Unknown layer: nope");
        assert_eq!(
            fail(json!({"layer": "agg_spans", "group_by": []})).await,
            "group_by must be a non-empty list of field names"
        );
        assert_eq!(
            fail(json!({"layer": "agg_spans", "group_by": ["measured_l"]})).await,
            "group_by field not allowed: measured_l"
        );
        assert_eq!(
            fail(json!({"layer": "agg_spans", "group_by": ["id", "category_n", "type_name", "ducts", "id"]})).await,
            "group_by supports at most 4 fields"
        );
        let with_agg =
            |agg: Value| json!({"layer": "agg_spans", "group_by": ["category_n"], "aggs": [agg]});
        assert_eq!(
            fail(with_agg(json!({"field": "measured_l", "func": "median"}))).await,
            "agg func must be one of: sum, avg, min, max"
        );
        assert_eq!(
            fail(with_agg(json!({"field": "nonexistent_field", "func": "sum"}))).await,
            "agg field not in layer fields: nonexistent_field"
        );
        assert_eq!(fail(with_agg(json!({"func": "sum"}))).await, "agg field is required");
        assert_eq!(fail(with_agg(json!("sum"))).await, "each agg must be an object");
        assert_eq!(
            fail(json!({"layer": "agg_spans", "group_by": ["category_n"], "filters": {"secret_field": "x"}})).await,
            "filter not allowed: secret_field"
        );
    })
    .await;
}

// ── spatial.buffer ─────────────────────────────────────────────────────────

#[tokio::test]
async fn buffer_around_points_and_features() {
    with_fixture(|_| {}, |fx| async move {
        let s = &fx.schema;
        // A line around (-6.0, 37.001) and points near it and far from it.
        fx.exec(&format!(
            "CREATE TABLE {s}.buf_lines (id integer PRIMARY KEY, name varchar(50),
                 the_geom geometry(LineString, 4326) NOT NULL);
             INSERT INTO {s}.buf_lines VALUES
               (1, 'tramo_central', ST_GeomFromText('LINESTRING(-6.0 37.001, -6.0 37.002)', 4326));
             CREATE TABLE {s}.buf_points (id integer PRIMARY KEY, name varchar(50),
                 the_geom geometry(Point, 4326) NOT NULL);
             INSERT INTO {s}.buf_points VALUES
               (1, 'cerca_10m', ST_GeomFromText('POINT(-5.9999 37.0015)', 4326)),
               (2, 'cerca_40m', ST_GeomFromText('POINT(-5.9996 37.0015)', 4326)),
               (3, 'lejos_500m', ST_GeomFromText('POINT(-5.990 37.001)', 4326));
             CREATE TABLE {s}.buf_codes (code varchar(10) PRIMARY KEY,
                 the_geom geometry(Point, 4326) NOT NULL);
             INSERT INTO {s}.buf_codes VALUES ('17', ST_GeomFromText('POINT(-6.0 37.0015)', 4326));"
        ))
        .await;
        let mut codes = fx.layer("buf_codes", "buf_codes", "point", &[]);
        codes["id_col"] = json!("code");
        let ctx = fx.with_layers(json!([
            fx.layer("buf_lines", "buf_lines", "line", &["name"]),
            fx.layer("buf_points", "buf_points", "point", &["name"]),
            codes,
        ]));
        let bbox = json!({"west": -6.005, "south": 36.999, "east": -5.995, "north": 37.005});
        let center = json!({"lon": -6.0, "lat": 37.0015});

        // A 50 m buffer around a point finds the two near points, closest first.
        let data = ok(
            &ctx,
            "spatial.buffer",
            json!({"target_layer": "buf_points", "buffer_m": 50, "source_point": center, "bbox": bbox}),
        )
        .await;
        assert_eq!(
            keys(&data),
            vec![
                "target_layer", "source", "buffer_m", "bbox", "filters", "count_total", "limit", "items",
                "include_geom"
            ]
        );
        assert_eq!(data["source"], json!({"type": "point", "lon": -6.0, "lat": 37.0015}));
        assert_eq!(data["buffer_m"].to_string(), "50.0");
        assert_eq!(data["count_total"], 2);
        assert_eq!(column(&data["items"], "name"), vec!["cerca_10m", "cerca_40m"]);
        assert_eq!(
            keys(&data["items"][0]),
            vec!["id", "name", "lon", "lat", "geom_type", "geom_dim", "length_m", "area_m2", "distance_m"]
        );
        let d = data["items"][0]["distance_m"].as_f64().unwrap();
        assert!(8.0 < d && d < 10.0, "{d}");

        // A small radius only finds the closest.
        let data = ok(
            &ctx,
            "spatial.buffer",
            json!({"target_layer": "buf_points", "buffer_m": 15, "source_point": center, "bbox": bbox}),
        )
        .await;
        assert_eq!(column(&data["items"], "name"), vec!["cerca_10m"]);

        // Buffer around a feature of another layer (a line).
        let data = ok(
            &ctx,
            "spatial.buffer",
            json!({"target_layer": "buf_points", "buffer_m": 60, "source_layer": "buf_lines", "source_id": 1,
                   "bbox": bbox, "include_geom": true, "limit": 9999}),
        )
        .await;
        assert_eq!(data["source"], json!({"type": "layer_element", "layer": "buf_lines", "id": 1}));
        assert_eq!(column(&data["items"], "name"), vec!["cerca_10m", "cerca_40m"]);
        assert_eq!(data["limit"], 200);
        assert!(data["items"][0]["geom_geojson"].as_str().unwrap().contains("Point"));

        // An integer id also finds a feature whose id column is text.
        let data = ok(
            &ctx,
            "spatial.buffer",
            json!({"target_layer": "buf_points", "buffer_m": 15, "source_layer": "buf_codes", "source_id": 17}),
        )
        .await;
        assert_eq!(column(&data["items"], "name"), vec!["cerca_10m"]);
        assert_eq!(data["bbox"], Value::Null);

        // Filters on the target: the id is always allowed.
        let data = ok(
            &ctx,
            "spatial.buffer",
            json!({"target_layer": "buf_points", "buffer_m": 100000, "source_point": center,
                   "filters": {"id": [2, 3], "name": null}}),
        )
        .await;
        assert_eq!(column(&data["items"], "name"), vec!["cerca_40m", "lejos_500m"]);
        assert_eq!(data["filters"], json!({"id": [2, 3]}));

        // Nothing within a tiny radius; the radius has a floor of 0.1 m.
        let data = ok(
            &ctx,
            "spatial.buffer",
            json!({"target_layer": "buf_points", "buffer_m": 0, "source_point": {"lon": -6.0, "lat": 37.0}}),
        )
        .await;
        assert_eq!((&data["count_total"], &data["items"]), (&json!(0), &json!([])));
        assert_eq!(data["buffer_m"].to_string(), "0.1");

        // A source feature that does not exist finds nothing.
        let data = ok(
            &ctx,
            "spatial.buffer",
            json!({"target_layer": "buf_points", "buffer_m": 60, "source_layer": "buf_lines", "source_id": 99}),
        )
        .await;
        assert_eq!(data["count_total"], 0);

        // Validation.
        let fail = |args: Value| {
            let ctx = ctx.clone();
            async move { err(&ctx, "spatial.buffer", args).await }
        };
        assert_eq!(
            fail(json!({"target_layer": "", "buffer_m": 100, "source_point": center})).await,
            "target_layer is required"
        );
        assert_eq!(
            fail(json!({"target_layer": "nope", "buffer_m": 100, "source_point": center})).await,
            "Unknown layer: nope"
        );
        let no_source = "Provide either source_point or both source_layer and source_id";
        assert_eq!(fail(json!({"target_layer": "buf_points", "buffer_m": 100})).await, no_source);
        assert_eq!(
            fail(json!({"target_layer": "buf_points", "buffer_m": 100, "source_layer": "buf_lines"})).await,
            no_source
        );
        assert_eq!(
            fail(json!({"target_layer": "buf_points", "buffer_m": 100, "source_layer": "nonexistent",
                        "source_id": 1}))
            .await,
            "Unknown source_layer: nonexistent"
        );
        assert_eq!(
            fail(json!({"target_layer": "buf_points", "buffer_m": 50, "source_point": center,
                        "filters": {"secret": "x"}}))
            .await,
            "filter not allowed: secret"
        );
    })
    .await;
}

// ── Network tools ──────────────────────────────────────────────────────────

/// Test network along the meridian -6.0 (about 111 m per 0.001° of latitude):
/// 1: A-B slow, 2: B-C slow, 3: A-C fiber (the shortcut), 4: C-D fiber.
async fn create_network(fx: &Fixture) -> Value {
    let s = &fx.schema;
    fx.exec(&format!(
        "CREATE TABLE {s}.net (id integer PRIMARY KEY, name varchar(100) NOT NULL, segment_type varchar(50),
             the_geom geometry(LineString, 4326) NOT NULL);
         INSERT INTO {s}.net (id, name, segment_type, the_geom) VALUES
           (1, 'A-B slow', 'slow', ST_GeomFromText('LINESTRING(-6.0 37.0, -6.0 37.001)', 4326)),
           (2, 'B-C slow', 'slow', ST_GeomFromText('LINESTRING(-6.0 37.001, -6.0 37.002)', 4326)),
           (3, 'A-C fiber', 'fiber', ST_GeomFromText('LINESTRING(-6.0 37.0, -6.0 37.002)', 4326)),
           (4, 'C-D fiber', 'fiber', ST_GeomFromText('LINESTRING(-6.0 37.002, -6.0 37.003)', 4326));"
    ))
    .await;
    json!([fx.layer("net", "net", "line", &["name", "segment_type"])])
}

fn net_bbox() -> Value {
    json!({"west": -6.001, "south": 36.999, "east": -5.999, "north": 37.004})
}

fn node(lat: f64) -> Value {
    json!({"lon": -6.0, "lat": lat})
}

fn sorted_ids(value: &Value) -> Vec<i64> {
    let mut ids: Vec<i64> = value.as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
    ids.sort();
    ids
}

fn reachable_lats(data: &Value) -> Vec<f64> {
    let mut lats: Vec<f64> = column(&data["reachable_nodes"], "lat").iter().map(|v| v.as_f64().unwrap()).collect();
    lats.sort_by(f64::total_cmp);
    lats
}

#[tokio::test]
async fn service_area_limits_costs_and_restrictions() {
    with_fixture(|_| {}, |fx| async move {
        let ctx = fx.with_layers(create_network(&fx).await);
        let base = |extra: Value| {
            let mut args = json!({
                "layer": "net", "origin_point": node(37.0), "max_snap_distance_m": 5, "bbox": net_bbox(),
                "include_geom": false,
            });
            for (key, value) in extra.as_object().unwrap() {
                args[key.as_str()] = value.clone();
            }
            args
        };

        // By distance: 150 m only reaches B; 230 m reaches A, B and C.
        let data =
            ok(&ctx, "spatial.network_service_area", base(json!({"metric": "length", "max_distance_m": 150}))).await;
        assert_eq!(
            keys(&data),
            vec![
                "layer", "reachable", "origin_point", "origin_snap_node", "origin_snap_m", "metric", "limits",
                "reachable_node_count", "reachable_segment_count", "reachable_segment_ids",
                "reachable_segment_types", "total_reachable_length_m", "total_reachable_cost", "coverage_summary",
                "reachable_nodes", "coverage_bbox", "service_segments"
            ]
        );
        assert_eq!((&data["reachable"], &data["metric"]), (&json!(true), &json!("length")));
        assert_eq!(data["limits"], json!({"max_cost": null, "max_distance_m": 150.0}));
        assert_eq!((&data["reachable_node_count"], &data["reachable_segment_count"]), (&json!(2), &json!(1)));
        assert_eq!(data["reachable_segment_ids"], json!([1]));
        assert_eq!(data["reachable_segment_types"], json!(["slow"]));
        assert_eq!(data["coverage_bbox"], json!({"west": -6.0, "south": 37.0, "east": -6.0, "north": 37.001}));
        assert_eq!(data["origin_snap_node"], json!({"lon": -6.0, "lat": 37.0}));
        assert!(data["origin_snap_m"].as_f64().unwrap() < 0.001);
        // Closest first, with its cost from the origin.
        assert_eq!(data["reachable_nodes"][0], json!({"lon": -6.0, "lat": 37.0, "cost_from_origin": 0.0}));
        let cost_b = data["reachable_nodes"][1]["cost_from_origin"].as_f64().unwrap();
        assert!((cost_b - 111.0).abs() < 1.0, "{cost_b}");
        let summary = &data["coverage_summary"];
        assert_eq!((&summary["total_network_nodes"], &summary["total_network_segments"]), (&json!(4), &json!(4)));
        assert_eq!(summary["node_coverage_ratio"], 0.5);
        assert_eq!(summary["segment_coverage_ratio"], 0.25);
        let length_ratio = summary["length_coverage_ratio"].as_f64().unwrap();
        assert!((length_ratio - 0.2).abs() < 0.001, "{length_ratio}");
        assert_eq!(
            keys(&data["service_segments"][0]),
            vec!["segment_id", "segment_name", "segment_type", "length_m", "edge_cost"]
        );

        let data =
            ok(&ctx, "spatial.network_service_area", base(json!({"metric": "length", "max_distance_m": 230}))).await;
        assert_eq!((&data["reachable_node_count"], &data["reachable_segment_count"]), (&json!(3), &json!(3)));
        assert_eq!(sorted_ids(&data["reachable_segment_ids"]), vec![1, 2, 3]);
        assert_eq!(data["coverage_bbox"]["north"], 37.002);

        // By cost: with fiber x0.5 and max_cost=120, C is reached through the
        // fiber shortcut (~111) but B is not through the slow segment (~222).
        let costs = json!({
            "metric": "cost", "max_cost": 120, "length_weight": 1.0,
            "segment_type_costs": {"slow": 2.0, "fiber": 0.5},
        });
        let data = ok(&ctx, "spatial.network_service_area", base(costs.clone())).await;
        assert_eq!((&data["metric"], &data["limits"]["max_cost"]), (&json!("cost"), &json!(120.0)));
        assert_eq!((&data["reachable_node_count"], &data["reachable_segment_ids"]), (&json!(2), &json!([3])));
        assert_eq!(reachable_lats(&data), vec![37.0, 37.002]);

        // Forbidding the shortcut leaves only the origin.
        let mut restricted = costs.clone();
        restricted["restrictions"] = json!({"forbidden_segment_ids": [3]});
        let data = ok(&ctx, "spatial.network_service_area", base(restricted)).await;
        assert_eq!(data["reachable"], true);
        assert_eq!((&data["reachable_node_count"], &data["reachable_segment_ids"]), (&json!(1), &json!([])));
        assert_eq!(reachable_lats(&data), vec![37.0]);
        assert_eq!(data["coverage_summary"]["total_network_segments"], 3);

        // The service area is consistent with the cost of the route A-C.
        let route = ok(
            &ctx,
            "spatial.route_cost",
            json!({"layer": "net", "start_point": node(37.0), "end_point": node(37.002), "metric": "cost",
                   "segment_type_costs": {"slow": 2.0, "fiber": 0.5}, "max_snap_distance_m": 5,
                   "bbox": net_bbox()}),
        )
        .await;
        assert_eq!((&route["path_found"], &route["segment_ids"]), (&json!(true), &json!([3])));
        let total_cost = route["total_cost"].as_f64().unwrap();
        let mut at_cost = costs.clone();
        at_cost["max_cost"] = json!(total_cost + 0.001);
        let data = ok(&ctx, "spatial.network_service_area", base(at_cost)).await;
        assert!(sorted_ids(&data["reachable_segment_ids"]).contains(&3));
        assert!(reachable_lats(&data).contains(&route["end_snap_node"]["lat"].as_f64().unwrap()));

        // Without limits, the default cost limit applies.
        let data = ok(&ctx, "spatial.network_service_area", base(json!({}))).await;
        assert_eq!(data["limits"], json!({"max_cost": 1500.0, "max_distance_m": null}));
        assert_eq!(data["reachable_node_count"], 4);
        let ratio = data["coverage_summary"]["cost_coverage_ratio"].as_f64().unwrap();
        assert!((ratio - 1.0).abs() < 1e-12, "{ratio}");

        // An origin too far from the network.
        let data = ok(
            &ctx,
            "spatial.network_service_area",
            json!({"layer": "net", "origin_point": {"lon": -6.2, "lat": 37.2}, "max_cost": 300,
                   "max_snap_distance_m": 20, "bbox": net_bbox()}),
        )
        .await;
        assert_eq!(data, json!({"layer": "net", "reachable": false, "reason": "snap_distance_exceeded"}));

        // Nothing in the bbox.
        let away = json!({"west": 0.0, "south": 0.0, "east": 0.1, "north": 0.1});
        let data = ok(
            &ctx,
            "spatial.network_service_area",
            json!({"layer": "net", "origin_point": node(37.0), "bbox": away}),
        )
        .await;
        assert_eq!(data, json!({"layer": "net", "reachable": false, "reason": "empty_graph"}));

        // Failures.
        let fail = |args: Value| {
            let ctx = ctx.clone();
            async move { err(&ctx, "spatial.network_service_area", args).await }
        };
        assert_eq!(fail(json!({"layer": "nope", "origin_point": node(37.0)})).await, "Unknown layer: nope");
        assert_eq!(
            fail(json!({"layer": "net", "origin_point": {"lon": -6.0}})).await,
            "origin_point.lon and origin_point.lat are required"
        );
        assert_eq!(
            fail(json!({"layer": "net", "origin_point": {"lon": "x", "lat": 1}})).await,
            "origin_point must contain numeric lon/lat"
        );
        assert_eq!(
            fail(json!({"layer": "net", "origin_point": node(37.0), "bbox": {"west": -6.1}})).await,
            "bbox must contain west/south/east/north"
        );
    })
    .await;
}

#[tokio::test]
async fn route_cost_and_network_trace() {
    with_fixture(|_| {}, |fx| async move {
        let ctx = fx.with_layers(create_network(&fx).await);
        let points = |from: f64, to: f64| json!({"layer": "net", "start_point": node(from), "end_point": node(to)});
        let with = |mut args: Value, extra: Value| {
            for (key, value) in extra.as_object().unwrap() {
                args[key.as_str()] = value.clone();
            }
            args
        };

        // By plain length, from B to D: B-C and C-D.
        let data = ok(&ctx, "spatial.network_trace", with(points(37.001, 37.003), json!({"bbox": net_bbox()}))).await;
        assert_eq!(
            keys(&data),
            vec![
                "layer", "path_found", "start_point", "end_point", "start_snap_node", "end_snap_node",
                "start_snap_m", "end_snap_m", "segment_ids", "segment_names", "total_length_m", "node_count",
                "path_items", "include_geom", "max_snap_distance_m"
            ]
        );
        assert_eq!(data["path_found"], true);
        assert_eq!(data["segment_ids"], json!([2, 4]));
        assert_eq!(data["segment_names"], json!(["B-C slow", "C-D fiber"]));
        assert_eq!((&data["node_count"], data["max_snap_distance_m"].to_string().as_str()), (&json!(3), "250.0"));
        assert_eq!(data["end_snap_node"], json!({"lon": -6.0, "lat": 37.003}));
        let total = data["total_length_m"].as_f64().unwrap();
        assert!((total - 222.0).abs() < 2.0, "{total}");
        assert_eq!(keys(&data["path_items"][0]), vec!["segment_id", "segment_name", "length_m"]);

        // With geometry; the points snap to the closest node.
        let data = ok(
            &ctx,
            "spatial.network_trace",
            json!({"layer": "net", "start_point": {"lon": -6.0001, "lat": 37.0001},
                   "end_point": {"lon": -5.9999, "lat": 37.0009}, "include_geom": true}),
        )
        .await;
        assert_eq!(data["segment_ids"], json!([1]));
        assert!(data["path_items"][0]["geom_geojson"].as_str().unwrap().contains("LineString"));
        let snap = data["start_snap_m"].as_f64().unwrap();
        assert!(10.0 < snap && snap < 20.0, "{snap}");

        // Start and end on the same node: a path of one node, no segments.
        let data = ok(&ctx, "spatial.network_trace", points(37.0, 37.0)).await;
        assert_eq!((&data["path_found"], &data["node_count"], &data["segment_ids"]), (&json!(true), &json!(1), &json!([])));
        assert_eq!(data["total_length_m"].to_string(), "0.0");

        // No path / too far / nothing in scope.
        let data = ok(
            &ctx,
            "spatial.network_trace",
            with(points(37.0, 37.5), json!({"max_snap_distance_m": 20})),
        )
        .await;
        assert_eq!(data["reason"], "snap_distance_exceeded");
        assert_eq!(
            keys(&data),
            vec![
                "layer", "path_found", "reason", "start_point", "end_point", "start_snap_m", "end_snap_m",
                "segment_ids", "segment_names", "total_length_m", "node_count", "include_geom"
            ]
        );
        let away = json!({"west": 0.0, "south": 0.0, "east": 0.1, "north": 0.1});
        let data = ok(&ctx, "spatial.network_trace", with(points(37.0, 37.003), json!({"bbox": away}))).await;
        assert_eq!((&data["path_found"], &data["reason"]), (&json!(false), &json!("no_segments_in_scope")));
        assert!(data.get("start_snap_m").is_none());

        // Cost: the slow segments at x10 lose against the shortcut; a penalty
        // on the shortcut turns it around. The cost of each edge is reported.
        let data = ok(
            &ctx,
            "spatial.route_cost",
            with(points(37.0, 37.002), json!({"segment_type_costs": {"slow": 10}})),
        )
        .await;
        assert_eq!(
            keys(&data),
            vec![
                "layer", "metric", "path_found", "start_point", "end_point", "start_snap_node", "end_snap_node",
                "start_snap_m", "end_snap_m", "segment_ids", "segment_types", "total_length_m", "total_cost",
                "node_count", "path_items", "cost_config", "restrictions_applied"
            ]
        );
        assert_eq!((&data["segment_ids"], &data["segment_types"]), (&json!([3]), &json!(["fiber"])));
        assert_eq!(data["cost_config"]["segment_type_costs"], json!({"slow": 10.0}));
        assert_eq!(
            data["restrictions_applied"],
            json!({"forbidden_segment_ids": [], "forbidden_segment_types": [], "max_segment_length_m": null})
        );
        assert_eq!(
            keys(&data["path_items"][0]),
            vec!["segment_id", "segment_name", "segment_type", "length_m", "edge_cost"]
        );

        let data = ok(
            &ctx,
            "spatial.route_cost",
            with(points(37.0, 37.002), json!({"segment_penalties": {"3": 500}, "include_geom": true})),
        )
        .await;
        assert_eq!(data["segment_ids"], json!([1, 2]));
        let (length, cost) = (data["total_length_m"].as_f64().unwrap(), data["total_cost"].as_f64().unwrap());
        assert!((length - cost).abs() < 1e-9 && (length - 222.0).abs() < 1.0, "{length} {cost}");
        assert!(data["path_items"][1]["geom_geojson"].as_str().unwrap().contains("LineString"));

        // Restrictions: by type, by id and by length. They are reported sorted.
        let data = ok(
            &ctx,
            "spatial.route_cost",
            with(points(37.0, 37.002), json!({"restrictions": {"forbidden_segment_types": ["fiber"]}})),
        )
        .await;
        assert_eq!(data["segment_ids"], json!([1, 2]));
        let data = ok(
            &ctx,
            "spatial.route_cost",
            with(
                points(37.0, 37.001),
                json!({"metric": "length", "restrictions": {"forbidden_segment_ids": [4, "2", " 10 "],
                                                              "max_segment_length_m": 150}}),
            ),
        )
        .await;
        assert_eq!((&data["metric"], &data["segment_ids"]), (&json!("length"), &json!([1])));
        assert_eq!(
            data["restrictions_applied"],
            json!({"forbidden_segment_ids": ["10", "2", "4"], "forbidden_segment_types": [],
                   "max_segment_length_m": 150.0})
        );
        // Only segment 1 is left (the shortcut is too long): D is not a node
        // any more and the end point is too far from what remains.
        let data = ok(
            &ctx,
            "spatial.route_cost",
            with(
                points(37.0, 37.003),
                json!({"max_snap_distance_m": 5, "restrictions": {"forbidden_segment_ids": [4, 2],
                                                                   "max_segment_length_m": 150}}),
            ),
        )
        .await;
        assert_eq!(data, json!({"layer": "net", "path_found": false, "reason": "snap_distance_exceeded"}));
        // A-B and C-D are left, not connected to each other.
        let data = ok(
            &ctx,
            "spatial.route_cost",
            with(points(37.0, 37.002), json!({"restrictions": {"forbidden_segment_ids": ["2", 10, " 3 "]}})),
        )
        .await;
        assert_eq!(data, json!({"layer": "net", "path_found": false, "reason": "no_path"}));

        assert_eq!(
            err(&ctx, "spatial.route_cost", json!({"layer": "net", "start_point": {"lat": 1}, "end_point": node(37.0)}))
                .await,
            "start_point.lon and start_point.lat are required"
        );
        assert_eq!(
            err(&ctx, "spatial.network_trace", json!({"layer": "net", "start_point": node(37.0), "end_point": {}}))
                .await,
            "end_point.lon and end_point.lat are required"
        );
    })
    .await;
}

#[tokio::test]
async fn network_over_multilines_utm_and_polygon_boundaries() {
    with_fixture(|_| {}, |fx| async move {
        let s = &fx.schema;
        // A MULTILINESTRING in UTM whose two parts are chained, with a
        // custom type column, and a square polygon.
        fx.exec(&format!(
            "CREATE TABLE {s}.cables (gid integer PRIMARY KEY, street_name text, kind text,
                 geom geometry(MultiLineString, 25830));
             INSERT INTO {s}.cables VALUES
               (1, 'Calle Uno', 'duct', ST_Transform(ST_GeomFromText(
                  'MULTILINESTRING((-6.0 37.0, -6.0 37.001), (-6.0 37.001, -6.0 37.002))', 4326), 25830)),
               (2, 'Calle Dos', 'aerial', ST_Transform(ST_GeomFromText(
                  'MULTILINESTRING((-6.0 37.002, -6.0 37.003))', 4326), 25830));
             CREATE TABLE {s}.blocks (id integer PRIMARY KEY, the_geom geometry(Polygon, 4326));
             INSERT INTO {s}.blocks VALUES (7, ST_MakeEnvelope(-6.001, 37.0, -6.0, 37.001, 4326));"
        ))
        .await;
        let cables = json!({
            "name": "cables", "table": "cables", "schema": s, "geom_col": "geom", "id_col": "gid",
            "fields": ["street_name", "kind"], "geometry_kind": "line", "srid": 25830,
        });
        let ctx = fx.with_layers(json!([cables, fx.layer("blocks", "blocks", "polygon", &[])]));

        // Each part of a multiline is a segment; names come from *_name and
        // the type from the column the request names.
        let data = ok(
            &ctx,
            "spatial.route_cost",
            json!({"layer": "cables", "start_point": node(37.0), "end_point": node(37.003),
                   "segment_type_field": "kind", "segment_type_costs": {"aerial": 3}}),
        )
        .await;
        assert_eq!(data["segment_ids"], json!([1, 1, 2]));
        assert_eq!(data["segment_types"], json!(["duct", "duct", "aerial"]));
        assert_eq!(data["path_items"][2]["segment_name"], "Calle Dos");
        let (length, cost) = (data["total_length_m"].as_f64().unwrap(), data["total_cost"].as_f64().unwrap());
        assert!((length - 333.0).abs() < 2.0 && (cost - 555.0).abs() < 3.0, "{length} {cost}");
        // Without the type column the segments have no type.
        let data = ok(
            &ctx,
            "spatial.route_cost",
            json!({"layer": "cables", "start_point": node(37.0), "end_point": node(37.003)}),
        )
        .await;
        assert_eq!(data["segment_types"], json!([null, null, null]));

        // Polygon layers: the edges of the outer ring are the network. From a
        // corner to the opposite one there are two sides.
        let data = ok(
            &ctx,
            "spatial.network_trace",
            json!({"layer": "blocks", "start_point": {"lon": -6.001, "lat": 37.0},
                   "end_point": {"lon": -6.0, "lat": 37.001}, "include_geom": true,
                   "bbox": {"west": -6.01, "south": 36.99, "east": -5.99, "north": 37.01}}),
        )
        .await;
        assert_eq!((&data["path_found"], &data["node_count"]), (&json!(true), &json!(3)));
        let ids = column(&data["path_items"], "segment_id");
        assert!(ids.iter().all(|id| id.as_str().unwrap().starts_with("7_1_")), "{ids:?}");
        assert_eq!(data["segment_names"], json!([null, null]));
        assert!(data["path_items"][0]["geom_geojson"].as_str().unwrap().contains("LineString"));
        let total = data["total_length_m"].as_f64().unwrap();
        assert!((total - 200.0).abs() < 3.0, "{total}");

        let data = ok(
            &ctx,
            "spatial.network_service_area",
            json!({"layer": "blocks", "origin_point": {"lon": -6.001, "lat": 37.0}, "max_distance_m": 100}),
        )
        .await;
        // The square has 4 corners and 4 sides; within 100 m only the corner
        // along the 89 m side is reached.
        assert_eq!(data["coverage_summary"]["total_network_nodes"], 4);
        assert_eq!(data["coverage_summary"]["total_network_segments"], 4);
        assert_eq!((&data["reachable_node_count"], &data["reachable_segment_count"]), (&json!(2), &json!(1)));
    })
    .await;
}

#[tokio::test]
async fn network_segments_are_cached_for_a_few_seconds() {
    // With the cache: a second request over the same layer and bbox does not
    // read the table again, whatever its points are.
    with_fixture(|settings| settings.gis_network_cache_ttl_s = 30.0, |fx| async move {
        let ctx = fx.with_layers(create_network(&fx).await);
        let s = &fx.schema;
        // Slow segments at x10: the route takes the shortcut (3) while it exists.
        let args = |to: f64, bbox: Value| {
            json!({"layer": "net", "start_point": node(37.0), "end_point": node(to), "bbox": bbox,
                   "segment_type_costs": {"slow": 10}})
        };

        let data = ok(&ctx, "spatial.route_cost", args(37.002, net_bbox())).await;
        assert_eq!(data["segment_ids"], json!([3]));

        fx.exec(&format!("DELETE FROM {s}.net WHERE id = 3")).await;
        let data = ok(&ctx, "spatial.route_cost", args(37.003, net_bbox())).await;
        assert_eq!(data["segment_ids"], json!([3, 4]), "served from the cache");
        // The other network tools share the rows (same layer, bbox and flags).
        let data = ok(
            &ctx,
            "spatial.network_service_area",
            json!({"layer": "net", "origin_point": node(37.0), "bbox": net_bbox()}),
        )
        .await;
        assert_eq!(data["coverage_summary"]["total_network_segments"], 4);

        // Another bbox or the geometry flag are other entries: they read the table.
        let mut wider = net_bbox();
        wider["east"] = json!(-5.99);
        let data = ok(&ctx, "spatial.route_cost", args(37.002, wider)).await;
        assert_eq!(data["segment_ids"], json!([1, 2]));
        let mut with_geom = args(37.002, net_bbox());
        with_geom["include_geom"] = json!(true);
        let data = ok(&ctx, "spatial.route_cost", with_geom).await;
        assert_eq!(data["segment_ids"], json!([1, 2]));

        // Emptying the cache makes the next request read again.
        geoagents_gis::clear_network_rows_cache();
        let data = ok(&ctx, "spatial.route_cost", args(37.002, net_bbox())).await;
        assert_eq!(data["segment_ids"], json!([1, 2]));
    })
    .await;

    // TTL 0 disables it: every request sees the current data.
    with_fixture(|settings| settings.gis_network_cache_ttl_s = 0.0, |fx| async move {
        let ctx = fx.with_layers(create_network(&fx).await);
        let args = json!({"layer": "net", "start_point": node(37.0), "end_point": node(37.002), "bbox": net_bbox(),
                          "segment_type_costs": {"slow": 10}});
        let data = ok(&ctx, "spatial.route_cost", args.clone()).await;
        assert_eq!(data["segment_ids"], json!([3]));
        fx.exec(&format!("DELETE FROM {}.net WHERE id = 3", fx.schema)).await;
        let data = ok(&ctx, "spatial.route_cost", args).await;
        assert_eq!(data["segment_ids"], json!([1, 2]));
    })
    .await;
}

// ── Inspection ─────────────────────────────────────────────────────────────

#[tokio::test]
async fn probe_and_inspect_follow_the_chosen_schemas_and_tables() {
    with_fixture(|_| {}, |fx| async move {
        let (net, city) = (fx.schema.clone(), format!("{}_city", fx.schema));
        fx.exec(&format!("CREATE SCHEMA {city}")).await;
        let outcome = AssertUnwindSafe(async {
            fx.exec(&format!(
                "CREATE TABLE {net}.nodes (id serial PRIMARY KEY, kind varchar(20), geom geometry(Point, 4326));
                 CREATE TABLE {net}.cables (gid serial PRIMARY KEY, name text, length_m numeric,
                     geom geometry(LineString, 25830));
                 CREATE TABLE {city}.nodes (id serial PRIMARY KEY, name text, geom geometry(Point, 4326));
                 CREATE TABLE {city}.districts (code text, name text, geom geometry(Polygon, 4326));
                 CREATE TABLE {city}.notes (id serial PRIMARY KEY, body text);
                 CREATE VIEW {city}.nodes_view AS SELECT id, name, geom FROM {city}.nodes;
                 INSERT INTO {net}.nodes (kind, geom) VALUES
                   ('cto', ST_SetSRID(ST_MakePoint(-6, 37), 4326)),
                   ('ont', ST_SetSRID(ST_MakePoint(-6.001, 37), 4326));
                 ANALYZE {net}.nodes;"
            ))
            .await;

            // Probe: what the viewer shows to choose schemas and layers.
            let result = inspect::probe_connection(&fx.settings, &fx.conn_cfg(json!({}))).await.unwrap();
            assert_eq!(keys(&result), vec!["server_version", "database", "postgis_version", "schemas", "table_count"]);
            assert_eq!(result["database"], fx.settings.db.name);
            let version = result["server_version"].as_str().unwrap();
            assert!(!version.is_empty() && !version.contains(' '), "{version}");
            assert!(!result["postgis_version"].as_str().unwrap().is_empty());
            assert!(result["table_count"].as_u64().unwrap() >= 5);

            let schemas = result["schemas"].as_array().unwrap();
            let names: Vec<&str> = schemas.iter().map(|s| s["name"].as_str().unwrap()).collect();
            let mut sorted = names.clone();
            sorted.sort();
            assert_eq!(names, sorted, "schemas sorted by name");
            let tables_of = |schema: &str| {
                schemas.iter().find(|s| s["name"] == schema).map(|s| s["tables"].clone()).unwrap_or(json!([]))
            };
            let net_tables = tables_of(&net);
            assert_eq!(column(&net_tables, "name"), vec!["cables", "nodes"]);
            assert_eq!(
                net_tables[0],
                json!({"name": "cables", "geom_col": "geom", "geom_type": "LINESTRING", "geometry_kind": "line",
                       "srid": 25830, "estimated_rows": null, "is_view": false})
            );
            assert_eq!(net_tables[1]["estimated_rows"], 2);
            // A table without geometry is not a layer; a view is, and says so.
            let city_tables = tables_of(&city);
            assert_eq!(column(&city_tables, "name"), vec!["districts", "nodes", "nodes_view"]);
            assert_eq!(city_tables[0]["geometry_kind"], "polygon");
            assert_eq!(city_tables[2]["is_view"], true);

            // Catalog of both schemas: the second "nodes" carries its schema.
            let agent = |conn: Value| fx.agent(json!([conn]), json!([]));
            let both = fx.conn_cfg(json!({"schemas": [net, city]}));
            let catalog = inspect::inspect_agent_gis(&fx.settings, &agent(both)).await.unwrap();
            let city_nodes = format!("{city}_nodes");
            assert_eq!(
                column(&json!(catalog), "name"),
                vec!["cables", "nodes", "districts", city_nodes.as_str(), "nodes_view"]
            );
            assert_eq!(
                catalog[0],
                json!({
                    "name": "cables", "table": "cables", "schema": net, "geom_col": "geom", "id_col": "gid",
                    "fields": ["name", "length_m"], "filter_fields": ["name", "length_m"],
                    "geometry_kind": "line", "srid": 25830, "geom_type": "LINESTRING", "_db_alias": "main",
                })
            );
            assert_eq!(keys(&catalog[0]).last(), Some(&"_db_alias"));
            // Category-like text columns bring their values.
            assert_eq!(catalog[1]["field_values"], json!({"kind": ["cto", "ont"]}));
            assert_eq!(keys(&catalog[1]).last(), Some(&"field_values"));
            // Without a usual id name nor an integer column, the id is "id".
            assert_eq!((&catalog[2]["id_col"], &catalog[2]["fields"]), (&json!("id"), &json!(["code", "name"])));
            assert_eq!((&catalog[3]["schema"], &catalog[3]["table"]), (&json!(city), &json!("nodes")));

            // Only the chosen tables.
            let chosen = fx.conn_cfg(json!({
                "schemas": [net, city], "tables": [format!("{net}.cables"), format!("{city}.districts")],
            }));
            let catalog = inspect::inspect_agent_gis(&fx.settings, &agent(chosen)).await.unwrap();
            assert_eq!(column(&json!(catalog), "name"), vec!["cables", "districts"]);

            // An old connection: only `schema`.
            let old = fx.conn_cfg(json!({"schema": city}));
            let catalog = inspect::inspect_agent_gis(&fx.settings, &agent(old)).await.unwrap();
            assert_eq!(column(&json!(catalog), "name"), vec!["districts", "nodes", "nodes_view"]);

            // The inspected catalog works with the tools, through the
            // connection of the agent (stored with its password encrypted).
            let conn = fx.conn_cfg(json!({"schemas": [net], "is_default": true}));
            let catalog = inspect::inspect_agent_gis(&fx.settings, &agent(conn.clone())).await.unwrap();
            let stored = geoagents_common::secrets::encrypt_connections(&fx.settings, &json!([conn]));
            let ctx = fx.ctx.with_agent(Arc::new(fx.agent(stored, json!(catalog))));
            let data =
                ok(&ctx, "spatial.query_layer", json!({"layer": "nodes", "filters": {"kind": "ont"}})).await;
            assert_eq!(data["count_total"], 1);
            assert_eq!(data["items"][0]["kind"], "ont");
            let data = ok(&ctx, "spatial.aggregate", json!({"layer": "nodes", "group_by": ["kind"]})).await;
            assert_eq!(data["total_groups"], 2);

            // No connections, no catalog.
            let none = fx.agent(json!([]), json!([]));
            assert!(inspect::inspect_agent_gis(&fx.settings, &none).await.unwrap().is_empty());
        })
        .catch_unwind()
        .await;
        fx.exec(&format!("DROP SCHEMA IF EXISTS {city} CASCADE")).await;
        if let Err(panic) = outcome {
            std::panic::resume_unwind(panic);
        }
    })
    .await;
}

#[tokio::test]
async fn inspection_reports_connection_failures() {
    with_fixture(|_| {}, |fx| async move {
        let bad = fx.conn_cfg(json!({"db_name": "ga_no_such_database", "alias": "remote"}));
        let error = inspect::probe_connection(&fx.settings, &bad).await.unwrap_err().to_string();
        assert!(error.contains("ga_no_such_database"), "{error}");

        let agent = fx.agent(json!([bad]), json!([]));
        let error = inspect::inspect_agent_gis(&fx.settings, &agent).await.unwrap_err().to_string();
        let db = &fx.settings.db;
        assert!(
            error.starts_with(&format!(
                "Error al conectar con 'remote' ({}:{}/ga_no_such_database): ",
                db.host, db.port
            )),
            "{error}"
        );
    })
    .await;
}

#[tokio::test]
async fn only_category_like_columns_are_sampled() {
    with_fixture(|_| {}, |fx| async move {
        let s = &fx.schema;
        fx.exec(&format!(
            "CREATE TABLE {s}.field_values (id serial, kind varchar(20), label text, note text, empty text);
             INSERT INTO {s}.field_values (kind, label, note)
               SELECT (ARRAY['cto','ont','olt'])[1 + g % 3], 'item-' || g,
                      CASE WHEN g = 1 THEN repeat('x', 80) END
               FROM generate_series(1, 60) g;"
        ))
        .await;
        let mut conn = fx.ctx.gis(&[]).await.unwrap();
        let columns: Vec<String> = ["kind", "label", "note", "empty"].iter().map(|c| c.to_string()).collect();
        let values = inspect::sample_field_values(&mut conn, s, "field_values", &columns).await.unwrap();
        // kind: few short values. label: too many distinct. note: a value too
        // long. empty: no values at all.
        assert_eq!(Value::Object(values), json!({"kind": ["cto", "olt", "ont"]}));
        // A column that does not exist is an error (the catalog then goes without values).
        let missing = vec!["nope".to_string()];
        assert!(inspect::sample_field_values(&mut conn, s, "field_values", &missing).await.is_err());
    })
    .await;
}

// ── Vector tiles ───────────────────────────────────────────────────────────

fn tile_for(lon: f64, lat: f64, z: i64) -> (i64, i64) {
    let n = (1i64 << z) as f64;
    let x = ((lon + 180.0) / 360.0 * n) as i64;
    let y = ((1.0 - lat.to_radians().tan().asinh() / std::f64::consts::PI) / 2.0 * n) as i64;
    (x, y)
}

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack.windows(needle.len()).any(|window| window == needle.as_bytes())
}

fn mvt_point_layer() -> Value {
    json!({
        "name": "mvt_pts", "table": "mvt_points", "geom_col": "the_geom", "id_col": "id",
        "fields": ["name", "kind"], "filter_fields": ["name"], "geometry_kind": "point", "srid": 4326,
        "geom_type": "POINT",
    })
}

fn mvt_utm_layer() -> Value {
    json!({
        "name": "mvt_lines", "table": "mvt_lines_utm", "geom_col": "geom", "id_col": "gid",
        "fields": ["name"], "filter_fields": ["name"], "geometry_kind": "line", "srid": 25830,
        "geom_type": "LINESTRING",
    })
}

fn mvt_polygon_layer() -> Value {
    json!({"name": "mvt_polys", "table": "mvt_test_polys", "geometry_kind": "polygon", "geom_type": "MULTIPOLYGON"})
}

#[tokio::test]
async fn tiles_contain_only_the_features_of_the_tile() {
    with_fixture(|_| {}, |fx| async move {
        let s = &fx.schema;
        fx.exec(&format!(
            "CREATE TABLE {s}.mvt_points (id serial PRIMARY KEY, name text, kind text,
                 the_geom geometry(Point, 4326));
             INSERT INTO {s}.mvt_points (name, kind, the_geom) VALUES
               ('sol', 'plaza', ST_SetSRID(ST_MakePoint({LON}, {LAT}), 4326)),
               ('lejos', 'x', ST_SetSRID(ST_MakePoint(2.17, 41.38), 4326));
             CREATE TABLE {s}.mvt_lines_utm (gid serial PRIMARY KEY, name text, geom geometry(LineString, 25830));
             INSERT INTO {s}.mvt_lines_utm (name, geom) VALUES ('tramo', ST_Transform(ST_SetSRID(
               ST_MakeLine(ST_MakePoint({LON} - 0.001, {LAT}), ST_MakePoint({LON} + 0.001, {LAT})), 4326), 25830));"
        ))
        .await;
        let with_schema = |mut layer: Value| {
            layer["schema"] = json!(s);
            layer
        };
        let (points, lines) = (with_schema(mvt_point_layer()), with_schema(mvt_utm_layer()));
        let ctx = fx.with_layers(json!([points.clone(), lines.clone()]));
        let z = 16;
        let (x, y) = tile_for(LON, LAT, z);

        // The layer name and the attributes travel as text inside the protobuf.
        let (sql, params) = mvt::build_tile_sql(&ctx, &points, z, x, y);
        let mut conn = ctx.gis(&[&points]).await.unwrap();
        let tile = conn.fetch_bytes(&sql, &params).await.unwrap().unwrap_or_default();
        assert!(!tile.is_empty());
        for expected in ["mvt_pts", "sol", "plaza", "fid", "kind"] {
            assert!(contains(&tile, expected), "{expected} is missing in the tile");
        }
        assert!(!contains(&tile, "lejos"));

        // Same query without encoding: one feature falls in the tile.
        let inner = format!(
            "{} SELECT count(*)::int FROM tile_features WHERE geom IS NOT NULL",
            sql.split("SELECT ST_AsMVT").next().unwrap()
        );
        let count = conn.fetch_value(&inner, &params[..params.len() - 1]).await.unwrap();
        assert_eq!(count, 1);

        // A projected layer is reprojected into the tile.
        let (sql, params) = mvt::build_tile_sql(&ctx, &lines, z, x, y);
        let tile = conn.fetch_bytes(&sql, &params).await.unwrap().unwrap_or_default();
        assert!(contains(&tile, "tramo") && contains(&tile, "mvt_lines"));

        // A tile without features is empty.
        let (sql, params) = mvt::build_tile_sql(&ctx, &points, z, x + 500, y);
        let tile = conn.fetch_bytes(&sql, &params).await.unwrap().unwrap_or_default();
        assert!(tile.is_empty());
    })
    .await;
}

#[tokio::test]
async fn tile_feature_limit_follows_the_settings() {
    let Some(mut settings) = settings() else { return };
    settings.gis_mvt_tile_max_features = 1;
    let ctx = offline_ctx(settings.clone());
    let (sql, params) = mvt::build_tile_sql(&ctx, &mvt_point_layer(), 16, 1, 1);
    assert!(sql.contains("LIMIT %s"));
    // 8 bounds, the limit and the layer name.
    assert_eq!(params.len(), 10);
    assert_eq!(params[8], P::Int(1));
    assert_eq!(params[9], P::Text("mvt_pts".into()));
    assert!(sql.contains("\"mvt_points\" src") && sql.contains("ST_Transform(bounds.query_geom, 4326)"));
    assert!(sql.contains("left(src.\"kind\"::text, 200) AS \"kind\""));

    settings.gis_mvt_tile_max_features = 0;
    let ctx = offline_ctx(settings);
    let (sql, params) = mvt::build_tile_sql(&ctx, &mvt_point_layer(), 16, 1, 1);
    assert!(!sql.contains("LIMIT"));
    assert_eq!(params.len(), 9);

    // A layer already in Web Mercator is neither reprojected nor is the box.
    let mut mercator = mvt_point_layer();
    mercator["srid"] = json!(3857);
    let (sql, _) = mvt::build_tile_sql(&ctx, &mercator, 16, 1, 1);
    assert!(!sql.contains("ST_Transform"));
}

// ── Style contract (no database needed) ────────────────────────────────────

fn settings() -> Option<Settings> {
    let settings = SETTINGS.clone();
    if settings.is_none() {
        eprintln!("skipped: settings could not be loaded");
    }
    settings
}

fn ids(layers: &[Value]) -> Vec<&str> {
    layers.iter().map(|l| l["id"].as_str().unwrap()).collect()
}

#[test]
fn style_layers_by_geometry_kind() {
    let Some(settings) = settings() else { return };
    let style = |cfg: Value| mvt::build_style_layers(&settings, &cfg, "#fff", None);
    assert_eq!(ids(&style(mvt_point_layer())), vec!["ui-mvt-mvt_pts-circle"]);
    assert_eq!(ids(&style(mvt_utm_layer())), vec!["ui-mvt-mvt_lines-line"]);
    assert_eq!(ids(&style(mvt_polygon_layer())), vec!["ui-mvt-mvt_polys-fill", "ui-mvt-mvt_polys-outline"]);

    // A generic geometry column gets every kind, each filtered by type.
    let layers = style(json!({"name": "mix", "table": "mix", "geometry_kind": "point", "geom_type": "GEOMETRY"}));
    assert_eq!(column(&json!(layers), "type"), vec!["fill", "line", "line", "circle"]);
    assert_eq!(layers[0]["filter"], json!(["==", ["geometry-type"], "Polygon"]));
    assert_eq!(layers[2]["filter"], json!(["==", ["geometry-type"], "LineString"]));
    assert_eq!(layers[3]["filter"], json!(["==", ["geometry-type"], "Point"]));
    // So does a layer without a known kind.
    assert_eq!(style(json!({"name": "x", "table": "x"})).len(), 4);
}

#[test]
fn style_layers_carry_source_layer_and_minzoom() {
    let Some(settings) = settings() else { return };
    let layers = mvt::build_style_layers(&settings, &mvt_point_layer(), "#123456", None);
    assert_eq!(
        layers[0],
        json!({
            "source-layer": "mvt_pts", "minzoom": mvt::mvt_min_zoom(&settings),
            "id": "ui-mvt-mvt_pts-circle", "type": "circle",
            "paint": {
                "circle-color": "#123456", "circle-opacity": 0.8,
                "circle-radius": ["interpolate", ["linear"], ["zoom"], 13, 2.5, 15, 5, 18, 7],
                "circle-stroke-color": ["step", ["zoom"], "#000000", 18, "#ffffff"],
                "circle-stroke-opacity": ["step", ["zoom"], 0.6, 18, 1],
                "circle-stroke-width": ["step", ["zoom"], 1, 18, 1.5],
            },
        })
    );
    assert_eq!(keys(&layers[0]), vec!["source-layer", "minzoom", "id", "type", "paint"]);
    assert!(layers[0].get("source").is_none());

    let layers = mvt::build_style_layers(&settings, &mvt_polygon_layer(), "#fff", Some(9));
    assert_eq!(layers[0]["minzoom"], 9);
    assert_eq!(layers[0]["paint"], json!({"fill-color": "#fff", "fill-opacity": 0.12}));
    assert_eq!(keys(&layers[1]), vec!["source-layer", "minzoom", "id", "type", "layout", "paint"]);
}

#[test]
fn bridge_orders_polygons_lines_points() {
    let Some(mut settings) = settings() else { return };
    settings.gis_mvt_min_zoom = 13;
    settings.gis_mvt_max_zoom = 18;
    let catalog = [
        mvt_point_layer(),
        mvt_utm_layer(),
        mvt_polygon_layer(),
        json!({"name": "no_table"}),
        json!({"name": "a/b", "table": "t"}),
        json!({"name": "capa ñ", "table": "t", "geometry_kind": "point"}),
    ];
    let bridge = mvt::build_bridge(&settings, &catalog, 7);
    assert_eq!(keys(&bridge), vec!["min_zoom", "max_zoom", "layers"]);
    assert_eq!((&bridge["min_zoom"], &bridge["max_zoom"]), (&json!(13), &json!(18)));
    assert_eq!(column(&bridge["layers"], "name"), vec!["mvt_polys", "mvt_lines", "mvt_pts", "capa ñ"]);

    let points = &bridge["layers"][2];
    assert_eq!(
        keys(points),
        vec!["name", "geometry_kind", "color", "source_layer", "tile_url_template", "style_layers"]
    );
    assert_eq!(points["tile_url_template"], "/api/gis/tiles/7/mvt_pts/{z}/{x}/{y}.mvt");
    assert_eq!(points["style_layers"][0]["id"], "ui-mvt-mvt_pts-circle");
    // The color goes by position in the catalog, skipped layers included.
    assert_eq!(column(&bridge["layers"], "color"), vec!["#f59e0b", "#10b981", "#6366f1", "#8b5cf6"]);
    assert_eq!(bridge["layers"][3]["tile_url_template"], "/api/gis/tiles/7/capa%20%C3%B1/{z}/{x}/{y}.mvt");

    // The maximum zoom is never below the minimum nor above what tiles allow.
    settings.gis_mvt_max_zoom = 5;
    assert_eq!(mvt::mvt_source_max_zoom(&settings), 13);
    settings.gis_mvt_max_zoom = 99;
    assert_eq!(mvt::mvt_source_max_zoom(&settings), 24);
}

#[test]
fn tile_fields_exclude_id_geom_and_are_capped() {
    let Some(mut settings) = settings() else { return };
    settings.gis_mvt_max_fields = 12;
    let mut fields = vec![json!("id"), json!("the_geom"), json!("geom"), json!("FID"), json!("ra\"ro"), json!(5)];
    fields.extend((0..40).map(|i| json!(format!("f{i}"))));
    let cfg = json!({"id_col": "id", "geom_col": "the_geom", "fields": fields});
    let fields = mvt::layer_mvt_fields(&settings, &cfg);
    assert_eq!(fields.len(), 12);
    assert_eq!(fields[0], "f0");
}
