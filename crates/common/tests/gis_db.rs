//! Integration tests of the GIS database access. They need a PostgreSQL with
//! PostGIS (DB_* variables, as the server); without one they are skipped.

use geoagents_common::tools::call_tool;
use geoagents_common::{db, params, App, Ctx, Registry, Settings};
use serde_json::json;

async fn test_ctx() -> Option<Ctx> {
    std::env::set_var("GEOAGENTS_DEBUG", "true");
    let settings = Settings::from_env().ok()?;
    let pool = db::connect(&settings.db).await.ok()?;
    Some(Ctx::new(App::new(settings, pool, Registry::new())))
}

#[tokio::test]
async fn decodes_rows_and_guards_the_session() {
    let Some(ctx) = test_ctx().await else {
        eprintln!("skipped: no database");
        return;
    };
    let mut conn = ctx.gis(&[]).await.unwrap();
    let row = conn
        .fetch_one(
            "SELECT %s::int AS i, %s::float8 AS f, %s AS t, 1.5::numeric AS n, %s::boolean AS b, \
             NULL::text AS z, ARRAY['a','b'] AS arr, '{\"k\":1}'::jsonb AS j, \
             DATE '2026-01-02' AS d, ST_AsText(ST_SetSRID(ST_MakePoint(%s, %s), 4326)) AS wkt",
            &params![7, 2.5, "it's", true, -6.0, 37.5],
        )
        .await
        .unwrap();
    assert_eq!(
        serde_json::Value::Object(row),
        json!({"i": 7, "f": 2.5, "t": "it's", "n": 1.5, "b": true, "z": null, "arr": ["a", "b"],
               "j": {"k": 1}, "d": "2026-01-02", "wkt": "POINT(-6 37.5)"})
    );

    // Read-only session: writes are rejected.
    let err = conn.execute("CREATE TABLE should_not_exist (id int)", &[]).await.unwrap_err();
    assert_eq!(err.code.as_deref(), Some("25006"), "{err}");

    // A text literal compares against an integer column (type inferred by the server).
    let n = conn.fetch_value("SELECT count(*)::int FROM (VALUES (1), (2)) v(x) WHERE x = %s", &params!["2"]).await.unwrap();
    assert_eq!(n, json!(1));
}

#[tokio::test]
async fn step_deadline_cancels_the_query() {
    let Some(ctx) = test_ctx().await else { return };
    let step = ctx.with_step_timeout(0.3);
    let mut conn = step.gis(&[]).await.unwrap();
    let err = conn.fetch_value("SELECT pg_sleep(5)", &[]).await.unwrap_err();
    assert!(err.is_timeout(), "{err:?}");
    drop(conn);
    // The pooled connection gets its normal timeout back.
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let mut conn = ctx.gis(&[]).await.unwrap();
    let timeout = conn.fetch_value("SHOW statement_timeout", &[]).await.unwrap();
    assert_eq!(timeout, json!("30s"));
}

#[tokio::test]
async fn utils_tools_run() {
    let Some(ctx) = test_ctx().await else { return };
    let result = call_tool(&ctx, "utils.ping", &json!({"message": "hi"}), 0.0).await;
    assert!(result.ok);
    assert_eq!(result.data, json!({"pong": "hi"}));
    let result = call_tool(&ctx, "utils.ping", &json!({}), 0.0).await;
    assert_eq!(result.error, "missing required field: message");
}
