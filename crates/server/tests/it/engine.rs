//! Tests that go through the real engine of the other crates: tools run by
//! `geoagents_core`, PostGIS queries of `geoagents_gis`. No LLM is involved:
//! the runs are direct tool calls.
//!
//! The GIS fixtures live in a schema of their own (`t_server_<random>`),
//! dropped at the end.

use std::time::Duration;

use axum::http::StatusCode;
use geoagents_server::{router, AppState};
use serde_json::{json, Value};

use crate::common::{Call, Harness};

async fn real_tools() -> Option<Harness> {
    Harness::with(true, |_| {}).await
}

#[tokio::test]
async fn mcp_run_gis_tool_runs_an_allowed_tool_as_the_user() {
    let Some(h) = real_tools().await else { return };
    let (user, token) = h.user("ana", false).await;
    let agent = h.agent("red", Some(user.id), json!({"tool_allowlist": ["utils.ping", "utils.now"]})).await;
    let call = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
        "name": "run_gis_tool",
        "arguments": {"agent": agent.id, "tool": "utils.ping", "args": {"message": "hola"}},
    }});
    let response = Call::post("/mcp").bearer(&token).json(call).send(&h.app).await;
    assert_eq!(response.status, StatusCode::OK, "{}", response.text());
    let result = response.json()["result"].clone();
    assert_eq!(result["isError"], false, "{result}");
    let data = &result["structuredContent"];
    assert_eq!(data["tool"], "utils.ping");
    assert_eq!(data["data"], json!({"pong": "hola"}));
    let run = h.stored_run(data["run_id"].as_i64().unwrap()).await;
    assert_eq!((run.user_id, run.status.as_str()), (Some(user.id), "succeeded"));
    assert_eq!(run.input_json, json!({"tool_call": {"name": "utils.ping", "args": {"message": "hola"}}}));

    // A tool that fails comes back as an error of the tool.
    let call = json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
        "name": "run_gis_tool", "arguments": {"agent": agent.id, "tool": "utils.ping"},
    }});
    let failed = Call::post("/mcp").bearer(&token).json(call).send(&h.app).await.json()["result"].clone();
    assert_eq!(failed["isError"], true, "{failed}");
    assert!(failed["content"][0]["text"].as_str().unwrap().starts_with("Error: "));
    h.cleanup().await;
}

#[tokio::test]
async fn direct_tool_call_executes_in_the_request_and_in_the_background() {
    let Some(h) = real_tools().await else { return };
    let (user, token) = h.user("ana", false).await;
    let agent = h.agent("demo", None, json!({"tool_allowlist": ["utils.ping"]})).await;
    let input = json!({"tool_call": {"name": "utils.ping", "args": {"message": "hi"}}});

    let run = h.run(agent.id, user.id, input.clone()).await.id;
    let response = Call::post(&format!("/api/runs/{run}/execute/")).token(&token).send(&h.app).await;
    assert_eq!(response.status, StatusCode::OK, "{}", response.text());
    let data = response.json();
    assert_eq!(data["status"], "succeeded");
    assert_eq!(data["output_json"]["data"], json!({"pong": "hi"}));
    let steps = Call::get(&format!("/api/runs/{run}/steps/")).token(&token).send(&h.app).await.json();
    assert!(steps.as_array().unwrap().iter().any(|step| step["name"] == "utils.ping"), "{steps}");

    // In the background with the real launcher of geoagents_core.
    let real = router(AppState::new(h.state.app.clone()));
    let run = h.run(agent.id, user.id, input).await.id;
    let started = Call::post(&format!("/api/runs/{run}/execute/?async=true")).token(&token).send(&real).await;
    assert_eq!(started.status, StatusCode::ACCEPTED, "{}", started.text());
    assert!(geoagents_core::background::wait_for_background_run(run, Some(Duration::from_secs(20))).await);
    let progress = Call::get(&format!("/api/runs/{run}/progress/")).token(&token).send(&real).await.json();
    assert_eq!((progress["status"].clone(), progress["done"].clone()), (json!("succeeded"), json!(true)), "{progress}");
    assert!(!progress["steps"].as_array().unwrap().is_empty());
    h.cleanup().await;
}

/// A schema with a table of points, and an agent whose catalog points to it.
struct Gis {
    h: Harness,
    schema: String,
    token: String,
    agent: i64,
}

impl Gis {
    async fn new() -> Option<Gis> {
        let h = real_tools().await?;
        let schema = format!("t_server_{}", h.tag);
        let statements = [
            format!("CREATE SCHEMA {schema}"),
            format!("CREATE TABLE {schema}.puntos (id serial PRIMARY KEY, nombre text, tipo text, geom geometry(Point, 4326))"),
            // Two points in Seville, one far away.
            format!(
                "INSERT INTO {schema}.puntos (nombre, tipo, geom) VALUES \
                 ('a', 'cto', ST_SetSRID(ST_MakePoint(-5.9845, 37.3891), 4326)), \
                 ('b', 'ont', ST_SetSRID(ST_MakePoint(-5.9840, 37.3895), 4326)), \
                 ('lejos', 'cto', ST_SetSRID(ST_MakePoint(2.1734, 41.3851), 4326))"
            ),
        ];
        for sql in &statements {
            if let Err(err) = sqlx::query(sql).execute(h.db()).await {
                eprintln!("skipped: no PostGIS fixtures ({err})");
                let _ = sqlx::query(&format!("DROP SCHEMA IF EXISTS {schema} CASCADE")).execute(h.db()).await;
                return None;
            }
        }
        let (user, token) = h.user("ana", false).await;
        let layer = json!({"name": "puntos", "table": "puntos", "schema": schema, "geom_col": "geom", "id_col": "id",
                           "fields": ["nombre", "tipo"], "filter_fields": ["tipo"], "geometry_kind": "point", "srid": 4326});
        let agent = h.agent("gis", Some(user.id), json!({"gis_layers_catalog": [layer]})).await.id;
        Some(Gis { h, schema, token, agent })
    }

    fn get(&self, path: &str) -> Call {
        Call::get(path).token(&self.token)
    }

    async fn cleanup(self) {
        sqlx::query(&format!("DROP SCHEMA IF EXISTS {} CASCADE", self.schema)).execute(self.h.db()).await.unwrap();
        self.h.cleanup().await;
    }
}

/// XYZ tile that contains a WGS84 point.
fn tile_of(lon: f64, lat: f64, z: u32) -> (i64, i64) {
    let n = f64::from(1u32 << z);
    let x = ((lon + 180.0) / 360.0 * n).floor();
    let lat = lat.to_radians();
    let y = ((1.0 - (lat.tan() + 1.0 / lat.cos()).ln() / std::f64::consts::PI) / 2.0 * n).floor();
    (x as i64, y as i64)
}

#[tokio::test]
async fn tiles_and_features_come_from_the_layer_of_the_agent() {
    let Some(t) = Gis::new().await else { return };
    let (x, y) = tile_of(-5.9845, 37.3891, 14);
    let tile = t.get(&format!("/api/gis/tiles/{}/puntos/14/{x}/{y}.mvt", t.agent)).send(&t.h.app).await;
    assert_eq!(tile.status, StatusCode::OK, "{}", tile.text());
    assert_eq!(tile.header("content-type"), "application/vnd.mapbox-vector-tile");
    assert_eq!(tile.header("cache-control"), "private, max-age=60");
    // The tile carries the layer and the attributes of the points in it.
    let body = String::from_utf8_lossy(&tile.body).into_owned();
    assert!(body.contains("puntos") && body.contains("nombre") && body.contains("cto"), "{body:?}");
    assert!(!body.contains("lejos"));

    let empty = t.get(&format!("/api/gis/tiles/{}/puntos/14/{}/{y}.mvt", t.agent, x + 50)).send(&t.h.app).await;
    assert_eq!((empty.status, empty.body.len()), (StatusCode::NO_CONTENT, 0));

    let features = t
        .get(&format!("/api/gis/features/?agent_id={}&layer=puntos&west=-6&south=37.3&east=-5.9&north=37.5", t.agent))
        .send(&t.h.app)
        .await;
    assert_eq!(features.status, StatusCode::OK, "{}", features.text());
    let features = features.json();
    assert_eq!((features["layer"].clone(), features["total"].clone(), features["count"].clone()), (json!("puntos"), json!(2), json!(2)));
    let mut names: Vec<&str> =
        features["features"].as_array().unwrap().iter().map(|f| f["properties"]["nombre"].as_str().unwrap()).collect();
    names.sort();
    assert_eq!(names, ["a", "b"]);
    assert_eq!(features["features"][0]["type"], "Feature");
    assert_eq!(features["features"][0]["geometry"]["type"], "Point");
    assert!(features["features"][0]["properties"].get("geom_geojson").is_none());

    let bridge = t.get(&format!("/api/gis/mvt/bridge/?agent_id={}", t.agent)).send(&t.h.app).await.json();
    assert!(bridge.to_string().contains(&format!("/api/gis/tiles/{}/puntos/{{z}}/{{x}}/{{y}}.mvt", t.agent)), "{bridge}");
    t.cleanup().await;
}

#[tokio::test]
async fn run_geojson_returns_the_features_of_the_answer() {
    let Some(t) = Gis::new().await else { return };
    let user_id: i64 = sqlx::query_scalar("SELECT owner_id FROM agents WHERE id = $1").bind(t.agent).fetch_one(t.h.db()).await.unwrap();
    let run = t.h.run(t.agent, user_id, json!({"goal": "puntos"})).await.id;
    let first: i32 = sqlx::query_scalar(&format!("SELECT id FROM {}.puntos WHERE nombre = 'a'", t.schema))
        .fetch_one(t.h.db())
        .await
        .unwrap();
    let output = json!({"map_selection": {"layers": [{"layer": "puntos", "role": "result", "ids": [first.to_string()]}]}});
    sqlx::query("UPDATE runs SET status = 'succeeded', output_json = $1 WHERE id = $2")
        .bind(&output)
        .bind(run)
        .execute(t.h.db())
        .await
        .unwrap();

    let geojson = t.get(&format!("/api/runs/{run}/geojson/")).send(&t.h.app).await;
    assert_eq!(geojson.status, StatusCode::OK, "{}", geojson.text());
    let geojson = geojson.json();
    assert_eq!(
        geojson.as_object().unwrap().keys().map(String::as_str).collect::<Vec<_>>(),
        ["type", "features", "run_id", "total", "truncated"]
    );
    assert_eq!((geojson["type"].clone(), geojson["run_id"].clone(), geojson["total"].clone()), (json!("FeatureCollection"), json!(run), json!(1)));
    assert_eq!(geojson["truncated"], false);
    assert_eq!(geojson["features"][0]["geometry"]["type"], "Point");

    // The same selection through the MCP tool.
    let call = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                      "params": {"name": "get_run_geojson", "arguments": {"run_id": run, "limit": 5}}});
    let result = Call::post("/mcp").bearer(&t.token).json(call).send(&t.h.app).await.json()["result"].clone();
    assert_eq!(result["isError"], false, "{result}");
    assert_eq!(result["structuredContent"]["features"].as_array().unwrap().len(), 1);
    t.cleanup().await;
}

#[tokio::test]
async fn connection_probe_and_inspection_read_the_real_database() {
    let Some(t) = Gis::new().await else { return };
    let db = t.h.state.settings().db.clone();
    let connection = json!({"alias": "main", "host": db.host, "port": db.port, "db_name": db.name, "user": db.user,
                            "password": db.password, "schemas": [t.schema], "_expanded": true});
    let probe = Call::post("/api/gis/connections/test/").token(&t.token).json(json!({"connection": connection}));
    let probe = probe.send(&t.h.app).await;
    assert_eq!(probe.status, StatusCode::OK);
    let probe = probe.json();
    assert_eq!(probe["ok"], true, "{probe}");
    assert_eq!(probe["database"], db.name);
    let schema = probe["schemas"].as_array().unwrap().iter().find(|schema| schema["name"] == t.schema).expect("the fixture schema");
    assert_eq!(schema["tables"][0]["name"], "puntos");
    assert_eq!(schema["tables"][0]["geometry_kind"], "point");

    let mut wrong = connection.clone();
    wrong["password"] = json!("not-the-password");
    wrong["user"] = json!("nobody_geoagents_test");
    let failed = Call::post("/api/gis/connections/test/").token(&t.token).json(json!({"connection": wrong})).send(&t.h.app).await;
    assert_eq!(failed.status, StatusCode::OK);
    assert_eq!(failed.json()["ok"], false);
    assert!(failed.json()["error"].as_str().is_some_and(|error| !error.is_empty()));

    // Saving the connection with the real engine builds the catalog from it.
    let real = router(AppState::new(t.h.state.app.clone()));
    let body = json!({"name": t.h.name("inspeccionado"), "gis_db_connections": [connection]});
    let created = Call::post("/api/agents/").token(&t.token).json(body).send(&real).await;
    assert_eq!(created.status, StatusCode::CREATED, "{}", created.text());
    let created = created.json();
    assert_eq!(created["gis_layers_count"], 1, "{created}");
    let layer = &created["gis_layers_catalog"][0];
    assert_eq!((layer["name"].clone(), layer["schema"].clone(), layer["_db_alias"].clone()), (json!("puntos"), json!(t.schema), json!("main")));
    assert_eq!(layer["field_values"]["tipo"], json!(["cto", "ont"]));
    assert_eq!(created["gis_db_connections"][0]["has_password"], true);
    assert!(created["gis_db_connections"][0].get("_expanded").is_none());

    // Without password in the form, the stored one is used for the same target.
    let id = created["id"].as_i64().unwrap();
    let mut stored = created["gis_db_connections"][0].clone();
    stored.as_object_mut().unwrap().remove("has_password");
    let again = Call::post("/api/gis/connections/test/").token(&t.token).json(json!({"connection": stored, "agent_id": id}));
    let again: Value = again.send(&t.h.app).await.json();
    assert_eq!(again["ok"], true, "{again}");
    t.cleanup().await;
}
