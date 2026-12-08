//! Shared setup of the integration tests: a context whose agent has a layer
//! catalog over tables created in a PostgreSQL schema unique to the test.

#![allow(dead_code)]

use std::future::Future;
use std::panic::{resume_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use futures::FutureExt;
use geoagents_common::models::Agent;
use geoagents_common::tools::call_tool;
use geoagents_common::{db, App, Ctx, Registry, Settings};
use serde_json::{json, Value};
use sqlx::postgres::PgPoolOptions;

pub const POINTS: &str = "pts";
pub const POINTS_W: &str = "pts_w";
pub const POINTS_UTM: &str = "pts_utm";
pub const LINES: &str = "lines";
pub const ZONES: &str = "zones";
pub const POLYS: &str = "polys";

/// Leaves out the "far" zone, point and line (lon ≈ -5.99).
pub fn bbox() -> Value {
    json!({"west": -6.005, "south": 36.995, "east": -5.995, "north": 37.005})
}

fn settings() -> Option<Settings> {
    if std::env::var("GEOAGENTS_BASE_DIR").is_err() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        std::env::set_var("GEOAGENTS_BASE_DIR", root);
    }
    std::env::set_var("GEOAGENTS_DEBUG", "true");
    Settings::from_env().ok()
}

fn registry() -> Registry {
    let mut registry = Registry::new();
    geoagents_geoproc::register_all(&mut registry);
    registry
}

fn layer(name: &str, table: &str, kind: &str, schema: &str) -> Value {
    json!({
        "name": name,
        "table": table,
        "schema": schema,
        "geom_col": "the_geom",
        "id_col": "id",
        "fields": ["name", "category"],
        "filter_fields": ["name", "category"],
        "geometry_kind": kind,
        "srid": 4326,
    })
}

fn catalog(schema: &str) -> Value {
    let mut points_w = layer(POINTS_W, "points", "point", schema);
    points_w["fields"] = json!(["name", "category", "weight"]);
    json!([
        layer(POINTS, "points", "point", schema),
        points_w,
        layer(LINES, "lines", "line", schema),
        layer(ZONES, "zones", "polygon", schema),
        {
            "name": POINTS_UTM, "table": "points_utm", "schema": schema,
            "geom_col": "geom", "id_col": "id", "fields": ["name"], "filter_fields": ["name"],
            "geometry_kind": "point", "_srid": 25830,
        },
        {
            "name": POLYS, "table": "bad_polys", "schema": schema,
            "geom_col": "the_geom", "id_col": "fid", "fields": ["ref"], "filter_fields": ["ref"],
            "geometry_kind": "polygon", "srid": 4326,
        },
    ])
}

fn agent(schema: &str) -> Agent {
    Agent {
        id: 0,
        name: format!("geoproc-test-{schema}"),
        owner_id: None,
        system_prompt: String::new(),
        is_active: true,
        profile: "investigate".to_string(),
        llm_model: String::new(),
        created_at: chrono::Utc::now(),
        tool_allowlist: json!([]),
        gis_db_connections: json!([]),
        gis_layers_catalog: catalog(schema),
        gis_catalog_updated_at: None,
    }
}

/// Context that never touches the database (the pool connects lazily): for
/// the checks that fail before any query.
pub fn offline_ctx() -> Ctx {
    let settings = settings().expect("settings");
    let pool = PgPoolOptions::new().connect_lazy_with(db::connect_options(&settings.db));
    Ctx::new(App::new(settings, pool, registry())).with_agent(Arc::new(agent("t_geoproc_offline")))
}

// Zones of ~89 x 111 m; the park overlaps the eastern 40 % of zona_res.
const FIXTURES: &str = "
    CREATE TABLE {s}.zones (
        id integer PRIMARY KEY,
        name varchar(50),
        category varchar(50),
        the_geom geometry(Polygon, 4326) NOT NULL
    );
    INSERT INTO {s}.zones VALUES
    (1, 'zona_res', 'residential', ST_MakeEnvelope(-6.001, 37.0, -6.0, 37.001, 4326)),
    (2, 'zona_com', 'commercial', ST_MakeEnvelope(-5.999, 37.0, -5.998, 37.001, 4326)),
    (3, 'zona_res_lejos', 'residential', ST_MakeEnvelope(-5.991, 37.0, -5.990, 37.001, 4326)),
    (4, 'zona_parque', 'park', ST_MakeEnvelope(-6.0004, 37.0, -6.0, 37.001, 4326));

    CREATE TABLE {s}.points (
        id integer PRIMARY KEY,
        name varchar(50),
        category varchar(50),
        weight integer,
        the_geom geometry(Point, 4326) NOT NULL
    );
    INSERT INTO {s}.points VALUES
    (1, 'cto_en_res', 'cto', 10, ST_GeomFromText('POINT(-6.0005 37.0005)', 4326)),
    (2, 'cto_en_com', 'cto', 20, ST_GeomFromText('POINT(-5.9985 37.0005)', 4326)),
    (3, 'ont_en_res', 'ont', 30, ST_GeomFromText('POINT(-6.0006 37.0006)', 4326)),
    (4, 'cto_fuera', 'cto', 40, ST_GeomFromText('POINT(-5.9905 37.0005)', 4326));

    CREATE TABLE {s}.lines (
        id integer PRIMARY KEY,
        name varchar(50),
        category varchar(50),
        the_geom geometry(LineString, 4326) NOT NULL
    );
    INSERT INTO {s}.lines VALUES
    (1, 'trunk_a', 'trunk', ST_GeomFromText('LINESTRING(-6.002 37.0005, -5.997 37.0005)', 4326)),
    (2, 'drop_a', 'drop', ST_GeomFromText('LINESTRING(-6.0007 36.9995, -6.0007 37.0015)', 4326)),
    (3, 'trunk_lejos', 'trunk', ST_GeomFromText('LINESTRING(-5.992 37.0005, -5.989 37.0005)', 4326));

    -- The same points in a projected SRID, with another geometry column name.
    CREATE TABLE {s}.points_utm (
        id integer PRIMARY KEY,
        name varchar(50),
        geom geometry(Point, 25830) NOT NULL
    );
    INSERT INTO {s}.points_utm
    SELECT id, name, ST_Transform(the_geom, 25830) FROM {s}.points;

    -- A valid square, a self-intersecting bowtie and two squares that overlap.
    CREATE TABLE {s}.bad_polys (
        fid integer PRIMARY KEY,
        ref varchar(50),
        the_geom geometry(Polygon, 4326)
    );
    INSERT INTO {s}.bad_polys VALUES
    (1, 'ok', ST_MakeEnvelope(10, 10, 10.001, 10.001, 4326)),
    (2, 'bowtie', ST_GeomFromText('POLYGON((20 20, 20.001 20.001, 20.001 20, 20 20.001, 20 20))', 4326)),
    (3, 'overlap_a', ST_MakeEnvelope(30, 30, 30.002, 30.002, 4326)),
    (4, 'overlap_b', ST_MakeEnvelope(30.001, 30.001, 30.003, 30.003, 4326));
";

static SCHEMA_SEQ: AtomicU32 = AtomicU32::new(0);

async fn setup() -> Option<(Ctx, String)> {
    let settings = settings()?;
    let pool = db::connect(&settings.db).await.ok()?;
    sqlx::query("SELECT postgis_version()").fetch_one(&pool).await.ok()?;

    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).ok()?.subsec_nanos();
    let schema = format!(
        "t_geoproc_{}_{}_{nanos}",
        std::process::id(),
        SCHEMA_SEQ.fetch_add(1, Ordering::Relaxed)
    );
    sqlx::raw_sql(&format!("CREATE SCHEMA {schema}")).execute(&pool).await.expect("create test schema");
    if let Err(err) = sqlx::raw_sql(&FIXTURES.replace("{s}", &schema)).execute(&pool).await {
        let _ = sqlx::raw_sql(&format!("DROP SCHEMA IF EXISTS {schema} CASCADE")).execute(&pool).await;
        panic!("fixtures: {err}");
    }
    let ctx = Ctx::new(App::new(settings, pool, registry())).with_agent(Arc::new(agent(&schema)));
    Some((ctx, schema))
}

/// Runs a test against the fixtures and drops its schema afterwards, also
/// when the test fails. Skipped when there is no database with PostGIS.
pub async fn with_fixtures<F, Fut>(test: F)
where
    F: FnOnce(Ctx) -> Fut,
    Fut: Future<Output = ()>,
{
    let Some((ctx, schema)) = setup().await else {
        eprintln!("skipped: no database with PostGIS");
        return;
    };
    let outcome = AssertUnwindSafe(test(ctx.clone())).catch_unwind().await;
    let dropped = sqlx::raw_sql(&format!("DROP SCHEMA IF EXISTS {schema} CASCADE")).execute(ctx.db()).await;
    if let Err(panic) = outcome {
        resume_unwind(panic);
    }
    dropped.expect("drop test schema");
}

/// Runs a tool as the runner does (arguments validated against the schema)
/// and returns its data; fails when the tool does.
pub async fn run(ctx: &Ctx, name: &str, args: Value) -> Value {
    let result = call_tool(ctx, name, &args, 0.0).await;
    assert!(result.ok, "{name} {args}: {}", result.error);
    result.data
}

/// Runs a tool that must fail and returns its error.
pub async fn run_err(ctx: &Ctx, name: &str, args: Value) -> String {
    let result = call_tool(ctx, name, &args, 0.0).await;
    assert!(!result.ok, "{name} {args} should fail: {}", result.data);
    result.error
}

/// Integer values of a key in a list of rows.
pub fn ints(rows: &Value, key: &str) -> Vec<i64> {
    rows.as_array().expect("array").iter().map(|row| row[key].as_i64().expect("integer")).collect()
}

pub fn float(value: &Value) -> f64 {
    value.as_f64().unwrap_or_else(|| panic!("not a number: {value}"))
}

pub fn assert_between(value: &Value, low: f64, high: f64) {
    let number = float(value);
    assert!(low < number && number < high, "{number} not in ({low}, {high})");
}
