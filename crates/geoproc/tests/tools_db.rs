//! The tools against PostGIS, over small fixture tables. They need the
//! database of the workspace `.env`; without it they are skipped.

mod common;

use common::{
    assert_between, bbox, float, ints, run, run_err, with_fixtures, LINES, POINTS, POINTS_UTM, POINTS_W, POLYS,
    ZONES,
};
use serde_json::{json, Value};

fn by_key<'a>(rows: &'a Value, key: &str, value: Value) -> &'a Value {
    rows.as_array()
        .expect("array")
        .iter()
        .find(|row| row[key] == value)
        .unwrap_or_else(|| panic!("no row with {key}={value} in {rows}"))
}

fn has_key(row: &Value, key: &str) -> bool {
    row.as_object().expect("object").contains_key(key)
}

// ── count_within, spatial_join, clip, grid_stats, difference, cluster_dbscan ──

#[tokio::test]
async fn count_within_counts_per_container() {
    with_fixtures(|ctx| async move {
        let data = run(&ctx, "spatial.count_within", json!({"source_layer": ZONES, "target_layer": POINTS})).await;
        assert_eq!(data["source_layer"], ZONES);
        assert_eq!(data["target_layer"], POINTS);
        assert_eq!(data["count_total"], 4);
        assert_eq!(data["limit"], 50);
        assert_eq!(data["min_count"], 0);
        // The fullest first; the park has no points and is still listed.
        assert_eq!(data["items"][0]["id"], 1);
        assert_eq!(data["items"][0]["count_within"], 2);
        assert_eq!(data["items"][0]["name"], "zona_res");
        assert_between(&data["items"][0]["centroid_lon"], -6.0006, -6.0004);
        assert_eq!(by_key(&data["items"], "id", json!(4))["count_within"], 0);

        // The limit is clamped.
        let data = run(
            &ctx,
            "spatial.count_within",
            json!({"source_layer": ZONES, "target_layer": POINTS, "limit": 9999}),
        )
        .await;
        assert_eq!(data["limit"], 200);

        // bbox + filters of both layers + min_count: the parameters of the
        // JOIN (text) go before the ones of the WHERE (numbers and text).
        let data = run(
            &ctx,
            "spatial.count_within",
            json!({
                "source_layer": ZONES, "target_layer": POINTS, "bbox": bbox(), "min_count": 1,
                "source_filters": {"category": ["residential", "commercial"]},
                "target_filters": {"category": "cto"},
            }),
        )
        .await;
        let mut ids = ints(&data["items"], "id");
        ids.sort();
        assert_eq!(ids, [1, 2]);
        assert_eq!(ints(&data["items"], "count_within"), [1, 1]);
    })
    .await;
}

#[tokio::test]
async fn spatial_join_attaches_the_zone_of_each_point() {
    with_fixtures(|ctx| async move {
        for join_type in ["nearest", "contains"] {
            let data = run(
                &ctx,
                "spatial.spatial_join",
                json!({
                    "source_layer": POINTS, "join_layer": ZONES, "join_type": join_type,
                    "join_fields": ["name", "category"], "bbox": bbox(),
                    "source_filters": {"category": "cto"},
                }),
            )
            .await;
            assert_eq!(data["join_type"], join_type);
            assert_eq!(data["join_fields"], json!(["name", "category"]));
            assert_eq!(data["count_total"], 2, "{join_type}");
            let first = by_key(&data["items"], "id", json!(1));
            assert_eq!((&first["join_name"], &first["join_category"]), (&json!("zona_res"), &json!("residential")));
            let second = by_key(&data["items"], "id", json!(2));
            assert_eq!((&second["join_name"], &second["join_category"]), (&json!("zona_com"), &json!("commercial")));
            if join_type == "nearest" {
                assert_eq!(float(&first["join_distance_m"]), 0.0);
                assert_eq!(float(&second["join_distance_m"]), 0.0);
            } else {
                assert!(!has_key(first, "join_distance_m"));
            }
        }

        // The default mode is nearest: the far point gets the far zone.
        let data = run(
            &ctx,
            "spatial.spatial_join",
            json!({"source_layer": POINTS, "join_layer": ZONES, "join_fields": ["name"], "source_filters": {"id": 4}}),
        )
        .await;
        assert_eq!(data["join_type"], "nearest");
        assert_eq!(data["items"][0]["join_name"], "zona_res_lejos");
    })
    .await;
}

#[tokio::test]
async fn clip_returns_the_intersected_part() {
    with_fixtures(|ctx| async move {
        // By bbox (no clip_layer) + filter, with and without geometry.
        let narrow = json!({"west": -6.001, "south": 36.995, "east": -6.0, "north": 37.005});
        for include_geom in [true, false] {
            let data = run(
                &ctx,
                "spatial.clip",
                json!({
                    "source_layer": LINES, "bbox": narrow, "source_filters": {"category": "trunk"},
                    "include_geom": include_geom,
                }),
            )
            .await;
            assert_eq!(data["count_total"], 1);
            assert_eq!(data["clip_layer"], Value::Null);
            assert_eq!(data["include_geom"], include_geom);
            assert_eq!(data["items"][0]["name"], "trunk_a");
            // Only the stretch inside the bbox remains: 0.001° ≈ 89 m.
            assert_between(&data["items"][0]["clipped_length_m"], 85.0, 93.0);
            assert_eq!(has_key(&data["items"][0], "clipped_geom"), include_geom);
        }

        // By a feature of another layer + filter of the source.
        let data = run(
            &ctx,
            "spatial.clip",
            json!({
                "source_layer": LINES, "clip_layer": ZONES, "clip_id": 1,
                "source_filters": {"category": ["drop"]}, "include_geom": false,
            }),
        )
        .await;
        assert_eq!(data["clip_layer"], ZONES);
        assert_eq!(data["clip_id"], 1);
        assert_eq!(data["items"][0]["name"], "drop_a");
        // drop_a crosses the zone from south to north: 0.001° of latitude ≈ 111 m.
        assert_between(&data["items"][0]["clipped_length_m"], 107.0, 115.0);

        // The geometry is included by default; polygons report their area.
        let data =
            run(&ctx, "spatial.clip", json!({"source_layer": ZONES, "clip_layer": ZONES, "clip_id": 4})).await;
        let clipped = by_key(&data["items"], "id", json!(1));
        assert_between(&clipped["clipped_area_m2"], 3500.0, 4400.0);
        assert!(clipped["clipped_geom"].as_str().unwrap().contains("Polygon"));
    })
    .await;
}

#[tokio::test]
async fn grid_stats_counts_per_cell() {
    with_fixtures(|ctx| async move {
        let data = run(&ctx, "spatial.grid_stats", json!({"layer": POINTS_W, "bbox": bbox(), "agg_field": "weight"})).await;
        assert_eq!(data["bbox"], json!({"west": -6.005, "south": 36.995, "east": -5.995, "north": 37.005}));
        assert_eq!(data["cell_size_m"], 100.0);
        assert_eq!((&data["grid_cols"], &data["grid_rows"]), (&json!(9), &json!(11)));
        assert_eq!(data["agg_field"], "weight");
        let cells = data["cells"].as_array().unwrap();
        assert_eq!(data["non_empty_cells"], cells.len());
        // The three points inside the bbox, each in one cell.
        assert_eq!(ints(&data["cells"], "count").iter().sum::<i64>(), 3);
        assert_eq!(ints(&data["cells"], "agg_sum").iter().sum::<i64>(), 60);
        assert!(cells[0]["cell_geom_json"].as_str().unwrap().contains("Polygon"));
        assert!(cells.iter().all(|cell| cell["col"].as_i64().unwrap() < 9 && cell["row"].as_i64().unwrap() < 11));

        // Filters go after the grid parameters; the cell size has a minimum.
        let data = run(
            &ctx,
            "spatial.grid_stats",
            json!({"layer": POINTS, "bbox": bbox(), "cell_size_m": 1, "filters": {"category": "cto"}}),
        )
        .await;
        assert_eq!(data["cell_size_m"], 10.0);
        assert_eq!((&data["grid_cols"], &data["grid_rows"]), (&json!(89), &json!(111)));
        assert_eq!(data["agg_field"], Value::Null);
        assert_eq!(ints(&data["cells"], "count").iter().sum::<i64>(), 2);
        assert!(!has_key(&data["cells"][0], "agg_sum"));
    })
    .await;
}

#[tokio::test]
async fn difference_subtracts_the_other_layer() {
    with_fixtures(|ctx| async move {
        // Both layers share the name of the geometry column, plus a subtract filter.
        let data = run(
            &ctx,
            "spatial.difference",
            json!({
                "source_layer": ZONES, "source_id": 1, "subtract_layer": ZONES,
                "subtract_filters": {"category": "park"},
            }),
        )
        .await;
        assert_eq!(data["source_id"], 1);
        assert_eq!(data["subtracted_features"], 1);
        assert_eq!(data["attributes"], json!({"id": 1, "name": "zona_res", "category": "residential"}));
        let ratio = float(&data["difference_area_m2"]) / float(&data["original_area_m2"]);
        assert!((ratio - 0.6).abs() < 0.005, "{ratio}");
        assert!(data["difference_geom"].as_str().unwrap().contains("Polygon"));

        // A filter that leaves nothing to subtract keeps the area.
        let data = run(
            &ctx,
            "spatial.difference",
            json!({
                "source_layer": ZONES, "source_id": 1, "subtract_layer": ZONES,
                "subtract_filters": {"category": ["commercial", "industrial"]}, "include_geom": false,
            }),
        )
        .await;
        assert_eq!(data["subtracted_features"], 0);
        assert!((float(&data["difference_area_m2"]) - float(&data["original_area_m2"])).abs() < 0.0005);
        assert_eq!(data["difference_geom"], Value::Null);

        let error = run_err(
            &ctx,
            "spatial.difference",
            json!({"source_layer": ZONES, "source_id": 99, "subtract_layer": ZONES}),
        )
        .await;
        assert_eq!(error, format!("Feature not found: {ZONES} id=99"));
    })
    .await;
}

#[tokio::test]
async fn cluster_dbscan_groups_the_close_points() {
    with_fixtures(|ctx| async move {
        for layer in [POINTS, POINTS_UTM] {
            let data = run(
                &ctx,
                "spatial.cluster_dbscan",
                json!({"layer": layer, "eps_m": 50, "min_points": 2, "limit": 9999}),
            )
            .await;
            assert_eq!(data["eps_m"], 50.0);
            assert_eq!(data["min_points"], 2);
            assert_eq!(data["total_features"], 4, "{layer}");
            // Points 1 and 3 are ~18 m apart; the others are on their own.
            let features = &data["features"];
            assert_eq!(features.as_array().unwrap().len(), 4);
            assert_eq!(by_key(features, "id", json!(1))["cluster_id"], 0);
            assert_eq!(by_key(features, "id", json!(3))["cluster_id"], 0);
            assert_eq!(by_key(features, "id", json!(2))["cluster_id"], Value::Null);
            assert_between(&by_key(features, "id", json!(1))["lon"], -6.00051, -6.00049);
            let cluster = by_key(&data["cluster_summary"], "cluster_id", json!(0));
            assert_eq!(cluster["count"], 2);
            assert_between(&cluster["centroid_lon"], -6.0006, -6.0005);
        }

        // With bbox and filter only the two cto inside the bbox remain, too
        // far from each other to form a cluster.
        let data = run(
            &ctx,
            "spatial.cluster_dbscan",
            json!({"layer": POINTS, "eps_m": 50, "min_points": 2, "bbox": bbox(), "filters": {"category": "cto"}}),
        )
        .await;
        assert_eq!(data["total_features"], 2);
        assert!(data["cluster_summary"].as_array().unwrap().iter().all(|row| row["cluster_id"].is_null()));
    })
    .await;
}

// ── convex_hull, voronoi, measure, overlay, nearest_neighbor, within_distance, topology_check ──

#[tokio::test]
async fn convex_hull_wraps_the_features() {
    with_fixtures(|ctx| async move {
        for layer in [POINTS, POINTS_UTM] {
            let data = run(&ctx, "spatial.convex_hull", json!({"layer": layer, "bbox": bbox()})).await;
            assert_eq!(data["feature_count"], 3, "{layer}");
            assert!(float(&data["hull_area_m2"]) > 0.0);
            assert_between(&data["centroid_lon"], -6.001, -5.998);
            assert_between(&data["centroid_lat"], 37.0, 37.001);
            assert!(data["hull_geom"].as_str().unwrap().contains("Polygon"));
        }

        let data = run(
            &ctx,
            "spatial.convex_hull",
            json!({"layer": POINTS, "filters": {"category": "cto"}, "include_geom": false}),
        )
        .await;
        assert_eq!(data["feature_count"], 3);
        assert_eq!(data["filters"], json!({"category": "cto"}));
        assert!(!has_key(&data, "hull_geom"));

        let error = run_err(&ctx, "spatial.convex_hull", json!({"layer": POINTS, "filters": {"name": "nobody"}})).await;
        assert_eq!(error, "No features found to compute convex hull");
    })
    .await;
}

#[tokio::test]
async fn voronoi_gives_one_polygon_per_point() {
    with_fixtures(|ctx| async move {
        let data = run(&ctx, "spatial.voronoi", json!({"layer": POINTS, "limit": 9999})).await;
        assert_eq!(data["polygon_count"], 4);
        assert_eq!(data["include_geom"], true);
        assert_eq!(ints(&data["polygons"], "fid"), [1, 2, 3, 4]);
        let first = &data["polygons"][0];
        assert_eq!(first["name"], "cto_en_res");
        assert!(float(&first["voronoi_area_m2"]) >= 0.0);
        assert!(has_key(first, "voronoi_geom"));

        let data = run(
            &ctx,
            "spatial.voronoi",
            json!({"layer": POINTS_UTM, "bbox": bbox(), "include_geom": false}),
        )
        .await;
        assert_eq!(ints(&data["polygons"], "fid"), [1, 2, 3]);
        assert!(!has_key(&data["polygons"][0], "voronoi_geom"));
    })
    .await;
}

#[tokio::test]
async fn measure_depends_on_the_kind_of_geometry() {
    with_fixtures(|ctx| async move {
        // Lines: ≈ 444 + 222 + 266 m.
        let data = run(&ctx, "spatial.measure", json!({"layer": LINES})).await;
        assert_eq!(data["geometry_type"], "line");
        assert_eq!(data["group_by"], Value::Null);
        assert_eq!(data["totals"]["feature_count"], 3);
        assert_between(&data["totals"]["total_length_m"], 900.0, 960.0);
        assert_between(&data["totals"]["min_length_m"], 215.0, 230.0);
        assert!(!has_key(&data, "groups"));

        let data = run(&ctx, "spatial.measure", json!({"layer": LINES, "group_by": "category"})).await;
        assert_eq!(data["group_count"], 2);
        assert_eq!(data["groups"][0]["category"], "trunk");
        assert_eq!(data["groups"][0]["feature_count"], 2);
        assert_between(&data["groups"][1]["total_length_m"], 215.0, 230.0);
        assert!(!has_key(&data, "totals"));

        // Polygons: three zones of ≈ 9870 m² and the park (40 % of one).
        let data = run(&ctx, "spatial.measure", json!({"layer": ZONES})).await;
        assert_eq!(data["geometry_type"], "polygon");
        assert_between(&data["totals"]["total_area_m2"], 31000.0, 36000.0);
        assert!(float(&data["totals"]["total_perimeter_m"]) > 0.0);

        // Points only have a count; bbox and filter together.
        let data = run(
            &ctx,
            "spatial.measure",
            json!({"layer": POINTS, "bbox": bbox(), "filters": {"category": "cto"}}),
        )
        .await;
        assert_eq!(data["geometry_type"], "point");
        assert_eq!(data["totals"], json!({"feature_count": 2}));
    })
    .await;
}

#[tokio::test]
async fn overlay_modes() {
    with_fixtures(|ctx| async move {
        let args = |mode: &str, extra: Value| {
            let mut args = json!({
                "layer_a": ZONES, "layer_b": ZONES, "mode": mode,
                "filters_a": {"category": "residential"}, "filters_b": {"category": "park"},
            });
            args.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            args
        };

        // The park covers 40 % of one residential zone (≈ 9870 m²).
        let data = run(&ctx, "spatial.overlay", args("intersect", json!({}))).await;
        assert_eq!(data["mode"], "intersect");
        assert_between(&data["result_area_m2"], 3500.0, 4400.0);
        assert_eq!(data["is_empty"], false);
        assert!(!has_key(&data, "result_geom"));

        let data = run(&ctx, "spatial.overlay", args("DIFFERENCE", json!({"include_geom": true}))).await;
        assert_eq!(data["mode"], "difference");
        assert_between(&data["result_area_m2"], 15000.0, 16600.0);
        assert!(data["result_geom"].as_str().unwrap().contains("Polygon"));

        // With the bbox the far residential zone is left out of both sides.
        let data = run(&ctx, "spatial.overlay", args("union", json!({"bbox": bbox()}))).await;
        assert_between(&data["result_area_m2"], 9400.0, 10300.0);

        // Nothing in common: empty result with area 0.
        let data = run(
            &ctx,
            "spatial.overlay",
            args("intersect", json!({"filters_b": {"category": "commercial"}, "include_geom": true})),
        )
        .await;
        assert_eq!(data["is_empty"], true);
        assert_eq!(data["result_area_m2"], 0.0);
    })
    .await;
}

#[tokio::test]
async fn nearest_neighbor_pairs() {
    with_fixtures(|ctx| async move {
        // bbox + source filter + neighbor filter + max_distance_m at once.
        let data = run(
            &ctx,
            "spatial.nearest_neighbor",
            json!({
                "source_layer": POINTS, "neighbor_layer": ZONES, "neighbor_fields": ["name"],
                "max_distance_m": 200, "bbox": bbox(),
                "source_filters": {"category": "cto"}, "neighbor_filters": {"category": "commercial"},
            }),
        )
        .await;
        assert_eq!(data["pair_count"], 2);
        assert_eq!(data["max_distance_m"], 200);
        // The closest pair first.
        assert_eq!(ints(&data["pairs"], "src_fid"), [2, 1]);
        let near = &data["pairs"][0];
        assert_eq!(near["nbr_name"], "zona_com");
        assert_eq!(near["src_name"], "cto_en_com");
        assert_eq!(near["nbr_fid"], 2);
        assert_eq!(float(&near["distance_m"]), 0.0);
        assert_between(&near["src_lon"], -5.9986, -5.9984);
        assert_between(&data["pairs"][1]["distance_m"], 100.0, 200.0);

        // The distance parameter is not mixed up with the ones of the bbox.
        let data = run(
            &ctx,
            "spatial.nearest_neighbor",
            json!({
                "source_layer": POINTS, "neighbor_layer": ZONES, "max_distance_m": 50, "bbox": bbox(),
                "source_filters": {"category": "cto"}, "neighbor_filters": {"category": "commercial"},
            }),
        )
        .await;
        assert_eq!(ints(&data["pairs"], "src_fid"), [2]);

        // Without max_distance every source has a neighbor.
        let data =
            run(&ctx, "spatial.nearest_neighbor", json!({"source_layer": POINTS, "neighbor_layer": LINES})).await;
        assert_eq!(data["pair_count"], 4);
        assert_eq!(data["max_distance_m"], Value::Null);

        // Same projected SRID on both sides: the distance filter is native.
        let data = run(
            &ctx,
            "spatial.nearest_neighbor",
            json!({
                "source_layer": POINTS_UTM, "neighbor_layer": POINTS_UTM, "neighbor_fields": ["name"],
                "max_distance_m": 5, "bbox": bbox(), "neighbor_filters": {"name": ["cto_en_res", "ont_en_res"]},
            }),
        )
        .await;
        assert_eq!(data["pair_count"], 2);
        for pair in data["pairs"].as_array().unwrap() {
            assert_eq!(pair["src_fid"], pair["nbr_fid"]);
            assert_eq!(pair["src_name"], pair["nbr_name"]);
            assert_eq!(float(&pair["distance_m"]), 0.0);
        }
    })
    .await;
}

#[tokio::test]
async fn within_distance_of_the_reference_layer() {
    with_fixtures(|ctx| async move {
        // bbox + source filter + reference filter, with and without min distance.
        let args = |include_min_distance: bool| {
            json!({
                "source_layer": POINTS, "reference_layer": LINES, "distance_m": 30, "bbox": bbox(),
                "source_filters": {"category": "cto"}, "reference_filters": {"category": "drop"},
                "include_min_distance": include_min_distance,
            })
        };
        let data = run(&ctx, "spatial.within_distance", args(true)).await;
        assert_eq!(data["distance_m"], 30.0);
        assert_eq!(data["total_within_distance"], 1);
        assert_eq!(data["returned"], 1);
        assert_eq!(ints(&data["features"], "fid"), [1]);
        assert_eq!(data["features"][0]["name"], "cto_en_res");
        assert_between(&data["features"][0]["centroid_lon"], -6.0006, -6.0004);
        // 0.0002° of longitude ≈ 22 m in EPSG:3857.
        assert_between(&data["features"][0]["min_distance_m"], 15.0, 30.0);

        let data = run(&ctx, "spatial.within_distance", args(false)).await;
        assert_eq!(data["total_within_distance"], 1);
        assert_eq!(ints(&data["features"], "fid"), [1]);
        assert!(!has_key(&data["features"][0], "min_distance_m"));
    })
    .await;
}

#[tokio::test]
async fn within_distance_returns_the_closest_first() {
    with_fixtures(|ctx| async move {
        let args = |extra: Value| {
            let mut args = json!({
                "source_layer": POINTS, "reference_layer": ZONES, "distance_m": 250, "bbox": bbox(),
                "reference_filters": {"category": "commercial"},
            });
            args.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            args
        };
        // 2 is inside the commercial zone; 1 and 3 are ~170 and ~180 m away.
        let data = run(&ctx, "spatial.within_distance", args(json!({}))).await;
        assert_eq!(ints(&data["features"], "fid"), [2, 1, 3]);
        let distances: Vec<f64> =
            data["features"].as_array().unwrap().iter().map(|f| float(&f["min_distance_m"])).collect();
        assert!(distances.windows(2).all(|pair| pair[0] <= pair[1]), "{distances:?}");
        assert_eq!(data["limit"], 100);

        // With a limit the closest ones stay, not the ones with the lowest id.
        let data = run(&ctx, "spatial.within_distance", args(json!({"limit": 1}))).await;
        assert_eq!(ints(&data["features"], "fid"), [2]);
        assert_eq!(data["total_within_distance"], 3);
        assert_eq!(data["returned"], 1);

        let data = run(&ctx, "spatial.within_distance", args(json!({"include_min_distance": false}))).await;
        assert_eq!(ints(&data["features"], "fid"), [1, 2, 3]);

        // A projected source layer.
        let data = run(
            &ctx,
            "spatial.within_distance",
            json!({"source_layer": POINTS_UTM, "reference_layer": ZONES, "distance_m": 250, "bbox": bbox(),
                   "reference_filters": {"category": "commercial"}}),
        )
        .await;
        assert_eq!(ints(&data["features"], "fid"), [2, 1, 3]);
    })
    .await;
}

#[tokio::test]
async fn topology_check_finds_invalid_geometries_and_overlaps() {
    with_fixtures(|ctx| async move {
        let data = run(&ctx, "spatial.topology_check", json!({"layer": ZONES, "limit": 9999})).await;
        assert_eq!(data["total_features_checked"], 4);
        assert_eq!(data["is_topologically_clean"], true);
        assert_eq!(data["invalid_geometry_count"], 0);
        assert_eq!(data["invalid_features"], json!([]));
        assert!(!has_key(&data, "overlapping_pairs_count"));

        let data = run(&ctx, "spatial.topology_check", json!({"layer": POLYS, "check_overlaps": false})).await;
        assert_eq!(data["total_features_checked"], 4);
        assert_eq!(data["is_topologically_clean"], false);
        assert_eq!(data["invalid_geometry_count"], 1);
        let invalid = &data["invalid_features"];
        assert_eq!(invalid.as_array().unwrap().len(), 1);
        assert_eq!(invalid[0]["fid"], 2);
        assert_eq!(invalid[0]["ref"], "bowtie");
        assert!(invalid[0]["issue"].as_str().unwrap().starts_with("invalid: "), "{invalid}");
        assert!(!has_key(&data, "overlapping_pairs_count"));

        let data = run(&ctx, "spatial.topology_check", json!({"layer": POLYS, "check_overlaps": true})).await;
        assert_eq!(data["overlapping_pairs_count"], 1);
        assert_eq!(data["overlapping_pairs"][0]["fid_a"], 3);
        assert_eq!(data["overlapping_pairs"][0]["fid_b"], 4);
        assert!(float(&data["overlapping_pairs"][0]["overlap_area_m2"]) > 0.0);

        // The bbox bounds what is checked.
        let data = run(
            &ctx,
            "spatial.topology_check",
            json!({"layer": POLYS, "bbox": {"west": 9, "south": 9, "east": 11, "north": 11}}),
        )
        .await;
        assert_eq!(data["total_features_checked"], 1);
        assert_eq!(data["is_topologically_clean"], true);
    })
    .await;
}

// ── centroid, dissolve ───────────────────────────────────────────────────────

#[tokio::test]
async fn centroid_lists_features_with_their_center() {
    with_fixtures(|ctx| async move {
        let data = run(&ctx, "spatial.centroid", json!({"layer": ZONES, "filters": {"category": ["residential"]}})).await;
        assert_eq!(data["count_total"], 2);
        assert_eq!(data["filters"], json!({"category": ["residential"]}));
        assert_eq!(data["bbox"], Value::Null);
        assert_eq!((&data["limit"], &data["offset"]), (&json!(100), &json!(0)));
        assert_eq!(ints(&data["items"], "id"), [1, 3]);
        let first = &data["items"][0];
        assert_eq!(first["name"], "zona_res");
        assert_eq!(first["geom_type"], "POLYGON");
        assert!((float(&first["centroid_lon"]) + 6.0005).abs() < 1e-6);
        assert!((float(&first["centroid_lat"]) - 37.0005).abs() < 1e-6);

        // Pagination keeps the total.
        let data = run(
            &ctx,
            "spatial.centroid",
            json!({"layer": ZONES, "filters": {"category": ["residential"]}, "limit": 1, "offset": 1}),
        )
        .await;
        assert_eq!(data["count_total"], 2);
        assert_eq!(ints(&data["items"], "id"), [3]);

        // A number filters an integer column and a text one alike; nulls,
        // range objects and empty lists are no filter.
        let data = run(
            &ctx,
            "spatial.centroid",
            json!({"layer": ZONES, "filters": {"id": 2, "name": null, "category": []}}),
        )
        .await;
        assert_eq!(ints(&data["items"], "id"), [2]);
        assert_eq!(data["filters"], json!({"id": 2, "category": []}));

        // Projected layer: bbox in 4326, centroid back in 4326.
        let data = run(&ctx, "spatial.centroid", json!({"layer": POINTS_UTM, "bbox": bbox(), "limit": 9999})).await;
        assert_eq!(data["limit"], 500);
        assert_eq!(data["bbox"], bbox());
        assert_eq!(ints(&data["items"], "id"), [1, 2, 3]);
        assert!((float(&data["items"][0]["centroid_lon"]) + 6.0005).abs() < 1e-6);
    })
    .await;
}

#[tokio::test]
async fn dissolve_merges_by_field() {
    with_fixtures(|ctx| async move {
        let data = run(&ctx, "spatial.dissolve", json!({"layer": ZONES, "dissolve_field": "category"})).await;
        assert_eq!(data["total_groups"], 3);
        assert_eq!(data["include_geom"], false);
        assert_eq!(data["limit"], 50);
        let groups = &data["dissolved_features"];
        assert_eq!(groups.as_array().unwrap().len(), 3);
        assert_eq!(groups[0]["category"], "residential");
        assert_eq!(groups[0]["feature_count"], 2);
        assert_between(&groups[0]["dissolved_area_m2"], 19000.0, 20500.0);
        assert!(!has_key(&groups[0], "dissolved_geom"));

        // Aggregations, bbox, filter and geometry.
        let data = run(
            &ctx,
            "spatial.dissolve",
            json!({
                "layer": POINTS_W, "dissolve_field": "category", "bbox": bbox(), "include_geom": true,
                "filters": {"category": ["cto", "ont"]},
                "aggs": [{"field": "weight", "func": "SUM"}, {"field": "weight", "func": "max", "alias": "heaviest"}],
            }),
        )
        .await;
        assert_eq!(data["total_groups"], 2);
        let cto = by_key(&data["dissolved_features"], "category", json!("cto"));
        assert_eq!(cto["feature_count"], 2);
        assert_eq!(cto["sum_weight"], 30);
        assert_eq!(cto["heaviest"], 20);
        assert!(cto["dissolved_geom"].as_str().unwrap().contains("MultiPoint"));
        assert_eq!(by_key(&data["dissolved_features"], "category", json!("ont"))["sum_weight"], 30);

        let data = run(&ctx, "spatial.dissolve", json!({"layer": ZONES, "dissolve_field": "category", "limit": 1})).await;
        assert_eq!(data["total_groups"], 3);
        assert_eq!(data["dissolved_features"].as_array().unwrap().len(), 1);
    })
    .await;
}
