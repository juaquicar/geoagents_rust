//! `spatial.count_within`: for each feature of the containing layer, how many
//! features of the target layer are within it (ST_Within).

use async_trait::async_trait;
use geoagents_common::gis::{quote_col, P};
use geoagents_common::util::{arg_i64, arg_str};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult};
use serde_json::{json, Value};

use crate::helpers::{bbox_of, bbox_schema, clamped, concat, fail, filters_arg_strict, push_bbox, FilterSql, Layer};

pub struct SpatialCountWithinTool;

#[async_trait]
impl Tool for SpatialCountWithinTool {
    fn name(&self) -> &'static str {
        "spatial.count_within"
    }

    fn description(&self) -> &'static str {
        "For each feature of source_layer, counts how many features of target_layer \
         are within its geometry (ST_Within). Returns one count per feature \
         of the containing layer. Ideal for questions like 'how many X are in each Y?'."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "source_layer": {
                    "type": "string",
                    "description": "Containing layer (e.g. green areas, parcels). Usually polygons.",
                },
                "target_layer": {
                    "type": "string",
                    "description": "Layer of features to count (e.g. streetlights, trees).",
                },
                "bbox": bbox_schema("Optional spatial filter on source_layer (WGS84)."),
                "source_filters": {"type": "object"},
                "target_filters": {"type": "object"},
                "min_count": {
                    "type": "integer",
                    "description": "Only returns features with at least N target features inside. Default 0.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of source features to return (1-200, default 50).",
                },
            },
            "required": ["source_layer", "target_layer"],
        })
    }

    async fn invoke(&self, ctx: &Ctx, args: &JsonMap) -> anyhow::Result<ToolResult> {
        let src_name = arg_str(args, "source_layer");
        let tgt_name = arg_str(args, "target_layer");
        if src_name.is_empty() || tgt_name.is_empty() {
            return fail("source_layer and target_layer are required");
        }
        let Some(src_cfg) = ctx.layer_cfg(&src_name) else {
            return fail(format!("Unknown source_layer: {src_name}"));
        };
        let Some(tgt_cfg) = ctx.layer_cfg(&tgt_name) else {
            return fail(format!("Unknown target_layer: {tgt_name}"));
        };

        let min_count = arg_i64(args, "min_count", 0).max(0);
        let limit = clamped(args, "limit", 50, 1, 200);

        let src = Layer::new(ctx, src_cfg);
        let tgt = Layer::new(ctx, tgt_cfg);
        let src_4326 = src.geom_4326("a.");
        let tgt_4326 = tgt.geom_4326("b.");
        let filter_sql = |prefix| FilterSql::new(prefix, "filter not allowed").skipping_empty_lists();

        // The JOIN comes before the WHERE in the SQL, and so do its parameters.
        let mut where_params = Vec::new();
        let mut join_params = Vec::new();

        let mut src_where = vec![format!("{} IS NOT NULL", src.geom("a."))];
        if let Some(bbox) = bbox_of(args.get("bbox"))? {
            push_bbox(&src.geom("a."), src.srid, bbox, &mut src_where, &mut where_params);
        }
        let src_filters = filters_arg_strict(args, "source_filters")?;
        if let Err(error) = filter_sql("a.").apply(&src_filters, &src.filter_fields, &mut src_where, &mut where_params)
        {
            return fail(error);
        }

        let mut tgt_join =
            vec![format!("ST_Within({tgt_4326}, {src_4326})"), format!("{} IS NOT NULL", tgt.geom("b."))];
        let tgt_filters = filters_arg_strict(args, "target_filters")?;
        if let Err(error) = filter_sql("b.").apply(&tgt_filters, &tgt.filter_fields, &mut tgt_join, &mut join_params)
        {
            return fail(error);
        }

        let src_select_cols: Vec<String> = std::iter::once(&src.id_col)
            .chain(src.fields.iter())
            .map(|f| format!("a.{}", quote_col(f)))
            .collect();
        let src_select_sql = src_select_cols.join(", ");
        let group_sql = format!("{src_select_sql}, {}", src.geom("a."));
        let tgt_id = format!("b.{}", tgt.qid());
        let having_sql =
            if min_count > 0 { format!("HAVING COUNT({tgt_id}) >= {min_count}") } else { String::new() };

        let sql = format!(
            "SELECT
                 {src_select_sql},
                 ST_X(ST_Centroid({src_4326}))::float AS centroid_lon,
                 ST_Y(ST_Centroid({src_4326}))::float AS centroid_lat,
                 COUNT({tgt_id})::int AS count_within
             FROM {src_table} a
             LEFT JOIN {tgt_table} b
                 ON {join_sql}
             WHERE {where_sql}
             GROUP BY {group_sql}
             {having_sql}
             ORDER BY count_within DESC
             LIMIT %s",
            src_table = src.table,
            tgt_table = tgt.table,
            join_sql = tgt_join.join(" AND "),
            where_sql = src_where.join(" AND "),
        );
        let params = concat(&[&join_params, &where_params, &[P::Int(limit)]]);

        let mut conn = ctx.gis(&[&src.cfg, &tgt.cfg]).await?;
        let items = conn.fetch_all(&sql, &params).await?;
        let count_total = items.len();

        Ok(ToolResult::ok(json!({
            "source_layer": src_name,
            "target_layer": tgt_name,
            "limit": limit,
            "min_count": min_count,
            "items": items,
            "count_total": count_total,
        })))
    }
}
