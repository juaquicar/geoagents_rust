//! Integration tests of the map selection against PostGIS: from the
//! selection of a run to GeoJSON features, and what the runner stores.

mod support;

use std::sync::Arc;

use geoagents_common::models::Run;
use geoagents_core::map_selection::{selection_for_run, selection_to_features};
use geoagents_core::runner::execute_run_with;
use serde_json::{json, Value};
use support::*;

const UUID: &str = "11111111-1111-1111-1111-111111111111";

fn catalog(schema: &str) -> Vec<Value> {
    vec![
        json!({"name": "portales", "table": "msel_portales", "geom_col": "the_geom", "id_col": "id",
               "geometry_kind": "point", "srid": 4326, "schema": schema}),
        json!({"name": "tramos", "table": "msel_tramos", "geom_col": "geom", "id_col": "gid",
               "geometry_kind": "line", "srid": 25830, "schema": schema}),
        json!({"name": "arquetas", "table": "msel_arquetas", "geom_col": "the_geom", "id_col": "uuid",
               "geometry_kind": "point", "srid": 4326, "schema": schema}),
    ]
}

/// The three layers of the Python test and a context with their agent.
async fn gis_fixture(env: &Env) -> (geoagents_common::Ctx, Vec<Value>) {
    let schema = &env.schema;
    for sql in [
        format!("CREATE TABLE {schema}.msel_portales (id serial PRIMARY KEY, the_geom geometry(Point, 4326))"),
        format!(
            "INSERT INTO {schema}.msel_portales (the_geom) \
             SELECT ST_SetSRID(ST_MakePoint(-3.70 + i * 0.001, 40.40), 4326) FROM generate_series(1, 20) i"
        ),
        format!("CREATE TABLE {schema}.msel_tramos (gid text PRIMARY KEY, geom geometry(LineString, 25830))"),
        format!(
            "INSERT INTO {schema}.msel_tramos VALUES \
             ('T-1', ST_Transform(ST_SetSRID(ST_MakeLine(ST_MakePoint(-3.70, 40.40), \
             ST_MakePoint(-3.69, 40.41)), 4326), 25830)), ('T-2', NULL)"
        ),
        format!("CREATE TABLE {schema}.msel_arquetas (uuid uuid PRIMARY KEY, the_geom geometry(Point, 4326))"),
        format!(
            "INSERT INTO {schema}.msel_arquetas VALUES ('{UUID}', ST_SetSRID(ST_MakePoint(-3.7, 40.4), 4326))"
        ),
    ] {
        sqlx::query(&sql).execute(env.db()).await.expect("fixture");
    }
    let catalog = catalog(schema);
    let agent = env.agent(&["spatial.query_layer"], json!({"gis_layers_catalog": catalog})).await;
    (env.ctx.with_agent(Arc::new(agent)), catalog)
}

fn layers_of(features: &[Value]) -> Vec<&str> {
    features.iter().map(|f| f["properties"]["layer"].as_str().unwrap()).collect()
}

#[tokio::test]
async fn reads_geometries_for_integer_text_and_uuid_ids() {
    with_env(|_| {}, vec![], |env| async move {
        let (ctx, catalog) = gis_fixture(&env).await;
        let selection = json!({"layers": [
            {"layer": "arquetas", "role": "source", "ids": [UUID]},
            {"layer": "tramos", "role": "result", "ids": ["T-1", "T-2", "no-existe"]},
            {"layer": "portales", "role": "result", "ids": ["1", "2"]},
        ]});
        let (features, truncated) = selection_to_features(&ctx, &selection, &catalog, 100).await.unwrap();
        assert!(!truncated);
        assert_eq!(layers_of(&features), ["arquetas", "tramos", "portales", "portales"]);

        let mut fids: Vec<i64> =
            features[2..].iter().map(|f| f["properties"]["fid"].as_i64().unwrap()).collect();
        fids.sort();
        assert_eq!(fids, [1, 2]);
        assert_eq!(
            features[0]["properties"],
            json!({"fid": UUID, "layer": "arquetas", "_feature_type": "source"})
        );
        assert_eq!(features[0]["type"], "Feature");
        assert_eq!(features[0]["geometry"], json!({"type": "Point", "coordinates": [-3.7, 40.4]}));
        // T-2 has no geometry; the one of T-1 comes reprojected to WGS84.
        assert_eq!(features[1]["properties"]["fid"], "T-1");
        assert_eq!(features[1]["properties"]["_feature_type"], "result");
        let start = &features[1]["geometry"]["coordinates"][0];
        assert!((start[0].as_f64().unwrap() + 3.70).abs() < 1e-4, "{start}");
        assert!((start[1].as_f64().unwrap() - 40.40).abs() < 1e-4, "{start}");
    })
    .await;
}

#[tokio::test]
async fn limit_truncates() {
    with_env(|_| {}, vec![], |env| async move {
        let (ctx, catalog) = gis_fixture(&env).await;
        let ids: Vec<String> = (1..=20).map(|i| i.to_string()).collect();
        let selection = json!({"layers": [
            {"layer": "portales", "role": "result", "ids": ids},
            {"layer": "arquetas", "role": "source", "ids": [UUID]},
        ]});
        let (features, truncated) = selection_to_features(&ctx, &selection, &catalog, 5).await.unwrap();
        assert_eq!(layers_of(&features), ["portales"; 5]);
        assert!(truncated);

        // A selection that was cut when it was built stays marked.
        let selection = json!({"layers": [], "truncated": true});
        assert!(selection_to_features(&ctx, &selection, &catalog, 5).await.unwrap().1);
    })
    .await;
}

#[tokio::test]
async fn ids_travel_as_parameters() {
    with_env(|_| {}, vec![], |env| async move {
        let (ctx, catalog) = gis_fixture(&env).await;
        let selection = json!({"layers": [
            {"layer": "tramos", "role": "result", "ids": ["T-1'); DROP TABLE msel_tramos; --"]},
            // An id that does not fit the integer column: the layer is left out without breaking the rest.
            {"layer": "portales", "role": "result", "ids": ["1 OR 1=1"]},
            {"layer": "arquetas", "role": "result", "ids": [UUID]},
        ]});
        let (features, _) = selection_to_features(&ctx, &selection, &catalog, 100).await.unwrap();
        assert_eq!(layers_of(&features), ["arquetas"]);
        let rows: i64 = sqlx::query_scalar(&format!("SELECT count(*) FROM {}.msel_tramos", env.schema))
            .fetch_one(env.db())
            .await
            .unwrap();
        assert_eq!(rows, 2);
    })
    .await;
}

#[tokio::test]
async fn layer_removed_from_catalog_is_not_read() {
    with_env(|_| {}, vec![], |env| async move {
        let (ctx, catalog) = gis_fixture(&env).await;
        let selection = json!({"layers": [{"layer": "portales", "role": "result", "ids": ["1"]}]});
        let (features, _) = selection_to_features(&ctx, &selection, &catalog[1..2], 100).await.unwrap();
        assert!(features.is_empty());
    })
    .await;
}

#[tokio::test]
async fn extra_features_are_returned_as_is_and_first() {
    with_env(|_| {}, vec![], |env| async move {
        let (ctx, catalog) = gis_fixture(&env).await;
        let line = json!({"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 1]]},
                          "properties": {"_feature_type": "connection"}});
        let selection = json!({"layers": [], "features": [line]});
        let (features, _) = selection_to_features(&ctx, &selection, &catalog, 100).await.unwrap();
        assert_eq!(features, [line.clone()]);

        // Support features do not use up the quota of the query.
        let selection = json!({
            "layers": [{"layer": "portales", "ids": ["3"]}],
            "features": [line, "no es una feature"],
        });
        let (features, truncated) = selection_to_features(&ctx, &selection, &catalog, 1).await.unwrap();
        assert_eq!(features.len(), 2);
        assert_eq!(features[0]["properties"]["_feature_type"], "connection");
        assert_eq!(features[1]["properties"], json!({"fid": 3, "layer": "portales", "_feature_type": "result"}));
        assert!(!truncated);
    })
    .await;
}

#[tokio::test]
async fn selection_of_a_run_is_stored_or_computed() {
    with_env(|_| {}, vec![], |env| async move {
        let (ctx, catalog) = gis_fixture(&env).await;
        let agent = ctx.agent.clone().unwrap();
        let with_output = |output: Value| {
            let agent_id = agent.id;
            let env = env.clone();
            async move {
                sqlx::query_as::<_, Run>(
                    "INSERT INTO runs (agent_id, status, output_json) VALUES ($1, 'succeeded', $2) RETURNING *",
                )
                .bind(agent_id)
                .bind(output)
                .fetch_one(env.db())
                .await
                .unwrap()
            }
        };

        // Stored selection.
        let stored = json!({"layers": [{"layer": "portales", "role": "result", "ids": ["3"]}],
                            "features": [], "truncated": false});
        let run = with_output(json!({"map_selection": stored})).await;
        assert_eq!(selection_for_run(&run, &agent), stored);
        let (features, _) =
            selection_to_features(&ctx, &selection_for_run(&run, &agent), &catalog, 100).await.unwrap();
        assert_eq!(features[0]["properties"]["fid"], 3);

        // Old run without a stored selection: computed from its steps.
        let run = with_output(json!({
            "plan": {"steps": []},
            "executed_outputs": [{"id": "s1", "type": "tool", "name": "spatial.query_layer", "ok": true,
                                  "data": {"layer": "portales", "items": [{"id": 4}]}}],
        }))
        .await;
        assert_eq!(
            selection_for_run(&run, &agent)["layers"],
            json!([{"layer": "portales", "role": "result", "ids": ["4"]}])
        );

        // Run of a direct tool: its output is the result of the tool.
        let run = with_output(json!({
            "ok": true, "tool": "spatial.query_layer", "error": "",
            "data": {"layer": "portales", "items": [{"id": 4}]},
        }))
        .await;
        let selection = selection_for_run(&run, &agent);
        let (features, _) = selection_to_features(&ctx, &selection, &catalog, 100).await.unwrap();
        assert_eq!(features.iter().map(|f| f["properties"]["fid"].clone()).collect::<Vec<_>>(), [json!(4)]);

        // Nothing to show.
        let run = with_output(json!({})).await;
        assert_eq!(selection_for_run(&run, &agent), json!({"layers": [], "features": [], "truncated": false}));
    })
    .await;
}

#[tokio::test]
async fn runner_stores_map_selection() {
    let tools = vec![fixed_tool("spatial.query_layer", json!({"layer": "portales", "items": [{"id": 2}, {"id": 5}]}))];
    with_env(|_| {}, tools, |env| async move {
        let (ctx, catalog) = gis_fixture(&env).await;
        let agent = ctx.agent.clone().unwrap();
        let run = env.run(&agent, json!({"goal": "portales"})).await;
        let llm = FakeLlm::new(vec![plan(vec![tool_step("s1", "portales", json!({}))])], "ok");

        let run = execute_run_with(&env.ctx, run.id, &llm).await.unwrap();

        assert_eq!(run.status, "succeeded", "{}", run.error);
        assert_eq!(
            run.output_json["map_selection"],
            json!({"layers": [{"layer": "portales", "role": "result", "ids": ["2", "5"]}],
                   "features": [], "truncated": false})
        );
        let (features, _) =
            selection_to_features(&ctx, &selection_for_run(&run, &agent), &catalog, 100).await.unwrap();
        let mut fids: Vec<i64> = features.iter().map(|f| f["properties"]["fid"].as_i64().unwrap()).collect();
        fids.sort();
        assert_eq!(fids, [2, 5]);
    })
    .await;
}
