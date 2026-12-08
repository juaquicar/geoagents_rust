//! `spatial.cluster_dbscan`: clusters the features of a layer by density with
//! ST_ClusterDBSCAN. The number of clusters is discovered, not given.

use async_trait::async_trait;
use geoagents_common::gis::{quote_col, P};
use geoagents_common::util::{arg_f64, arg_i64, arg_str, as_i64, num};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult};
use serde_json::{json, Value};

use crate::helpers::{bbox_of, bbox_schema, clamped, concat, fail, filters_arg, push_bbox, raw, FilterSql, Layer};

pub struct SpatialClusterDbscanTool;

#[async_trait]
impl Tool for SpatialClusterDbscanTool {
    fn name(&self) -> &'static str {
        "spatial.cluster_dbscan"
    }

    fn description(&self) -> &'static str {
        "Clusters features of a layer with DBSCAN (ST_ClusterDBSCAN). \
         Automatically discovers the number of clusters from the spatial density. \
         cluster_id = -1 means outlier (noise). \
         Returns the features with their cluster_id and a per-cluster summary."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "layer": {"type": "string"},
                "eps_m": {
                    "type": "number",
                    "description": "Neighborhood radius in meters. Features closer than eps_m form a cluster.",
                },
                "min_points": {
                    "type": "integer",
                    "description": "Minimum number of features for an area to count as a cluster (not noise). Default 3.",
                },
                "bbox": bbox_schema("Optional spatial filter (WGS84)."),
                "filters": {"type": "object"},
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of individual features to return (1-500, default 200). The per-cluster summary is always returned in full.",
                },
            },
            "required": ["layer", "eps_m"],
        })
    }

    async fn invoke(&self, ctx: &Ctx, args: &JsonMap) -> anyhow::Result<ToolResult> {
        let layer_name = arg_str(args, "layer");
        if layer_name.is_empty() {
            return fail("layer is required");
        }
        let Some(cfg) = ctx.layer_cfg(&layer_name) else {
            return fail(format!("Unknown layer: {layer_name}"));
        };

        let eps_m = arg_f64(args, "eps_m", 0.0);
        if eps_m <= 0.0 {
            return fail("eps_m must be greater than 0");
        }
        let min_points = arg_i64(args, "min_points", 3).max(1);
        let limit = clamped(args, "limit", 200, 1, 500);
        let Some(filters) = filters_arg(args, "filters") else {
            return fail("filters must be an object");
        };

        let layer = Layer::new(ctx, cfg);
        let qgeom = &layer.qgeom;
        let geom_4326 = layer.geom_4326("");

        let mut where_clauses = vec![format!("{qgeom} IS NOT NULL")];
        let mut params = Vec::new();
        if let Some(bbox) = bbox_of(args.get("bbox"))? {
            push_bbox(qgeom, layer.srid, bbox, &mut where_clauses, &mut params);
        }
        if let Err(error) = FilterSql::new("", "filter not allowed").apply(
            &filters,
            &layer.filter_fields,
            &mut where_clauses,
            &mut params,
        ) {
            return fail(error);
        }
        let where_sql = where_clauses.join(" AND ");

        let select_fields = std::iter::once(&layer.id_col)
            .chain(layer.fields.iter())
            .map(|f| quote_col(f))
            .collect::<Vec<_>>()
            .join(", ");
        let centroid_sql = format!(
            "ST_X(ST_Centroid({geom_4326}))::float AS lon, ST_Y(ST_Centroid({geom_4326}))::float AS lat"
        );
        // ST_ClusterDBSCAN works in 3857 (meters) so that eps is a distance.
        let geom_3857 =
            if layer.srid != 3857 { format!("ST_Transform({qgeom}, 3857)") } else { qgeom.clone() };
        let table = &layer.table;

        let features_sql = format!(
            "WITH clustered AS (
                 SELECT
                     {select_fields},
                     {centroid_sql},
                     ST_ClusterDBSCAN({geom_3857}, %s, %s) OVER () AS cluster_id
                 FROM {table}
                 WHERE {where_sql}
             )
             SELECT * FROM clustered
             ORDER BY
                 CASE WHEN cluster_id = -1 THEN 1 ELSE 0 END,
                 cluster_id
             LIMIT %s"
        );
        let summary_sql = format!(
            "WITH clustered AS (
                 SELECT
                     {centroid_sql},
                     ST_ClusterDBSCAN({geom_3857}, %s, %s) OVER () AS cluster_id
                 FROM {table}
                 WHERE {where_sql}
             )
             SELECT
                 cluster_id,
                 COUNT(*)::int AS count,
                 AVG(lon)::float AS centroid_lon,
                 AVG(lat)::float AS centroid_lat,
                 cluster_id = -1 AS is_noise
             FROM clustered
             GROUP BY cluster_id
             ORDER BY
                 CASE WHEN cluster_id = -1 THEN 1 ELSE 0 END,
                 count DESC"
        );

        let cluster_params = concat(&[&[P::Float(eps_m), P::Int(min_points)], &params]);
        let mut conn = ctx.gis(&[&layer.cfg]).await?;
        let features = conn.fetch_all(&features_sql, &concat(&[&cluster_params, &[P::Int(limit)]])).await?;
        let summary = conn.fetch_all(&summary_sql, &cluster_params).await?;

        let count_of = |row: &JsonMap| row.get("count").and_then(as_i64).unwrap_or(0);
        let is_noise = |row: &&JsonMap| row.get("cluster_id").and_then(Value::as_i64) == Some(-1);
        let noise_count = summary.iter().find(is_noise).map(count_of).unwrap_or(0);
        let cluster_count = summary.iter().filter(|row| !is_noise(row)).count();
        let total_features: i64 = summary.iter().map(count_of).sum();

        Ok(ToolResult::ok(json!({
            "layer": layer_name,
            "eps_m": num(eps_m),
            "min_points": min_points,
            "bbox": raw(args, "bbox"),
            "total_features": total_features,
            "cluster_count": cluster_count,
            "noise_count": noise_count,
            "cluster_summary": summary,
            "features": features,
        })))
    }
}
