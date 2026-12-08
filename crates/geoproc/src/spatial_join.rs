//! `spatial.spatial_join`: attaches to each feature of the source layer the
//! attributes of the feature of the join layer that contains it (`contains`)
//! or of the nearest one (`nearest`).

use async_trait::async_trait;
use geoagents_common::gis::{quote_col, P};
use geoagents_common::util::{arg_str, truthy};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult};
use serde_json::{json, Value};

use crate::helpers::{
    bbox_of, bbox_schema, clamped, fail, filters_arg_strict, push_bbox, py_str, FilterSql, Layer,
};

pub struct SpatialJoinTool;

#[async_trait]
impl Tool for SpatialJoinTool {
    fn name(&self) -> &'static str {
        "spatial.spatial_join"
    }

    fn description(&self) -> &'static str {
        "Attaches attributes of join_layer to each feature of source_layer based on a spatial relationship. \
         Mode 'contains': finds which join_layer feature contains each source feature. \
         Mode 'nearest': finds the join_layer feature nearest to each source feature."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "source_layer": {
                    "type": "string",
                    "description": "Layer of features to enrich.",
                },
                "join_layer": {
                    "type": "string",
                    "description": "Layer the attributes are taken from.",
                },
                "join_type": {
                    "type": "string",
                    "enum": ["contains", "nearest"],
                    "description": "'contains': the source feature must be within a join feature. 'nearest': it is joined to the nearest one.",
                },
                "join_fields": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Fields of join_layer to attach. Must be in the filter_fields of join_layer.",
                },
                "bbox": bbox_schema("Spatial filter on source_layer (WGS84)."),
                "source_filters": {"type": "object"},
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of source features to return (1-200, default 50).",
                },
            },
            "required": ["source_layer", "join_layer", "join_fields"],
        })
    }

    async fn invoke(&self, ctx: &Ctx, args: &JsonMap) -> anyhow::Result<ToolResult> {
        let src_name = arg_str(args, "source_layer");
        let join_name = arg_str(args, "join_layer");
        if src_name.is_empty() || join_name.is_empty() {
            return fail("source_layer and join_layer are required");
        }
        let Some(src_cfg) = ctx.layer_cfg(&src_name) else {
            return fail(format!("Unknown source_layer: {src_name}"));
        };
        let Some(join_cfg) = ctx.layer_cfg(&join_name) else {
            return fail(format!("Unknown join_layer: {join_name}"));
        };

        let mut join_type = arg_str(args, "join_type");
        if join_type.is_empty() {
            join_type = "nearest".to_string();
        }
        if join_type != "contains" && join_type != "nearest" {
            return fail("join_type must be 'contains' or 'nearest'");
        }

        let join_fields_arg = args.get("join_fields").filter(|v| truthy(v)).cloned().unwrap_or_else(|| json!([]));
        let join_fields: Vec<String> = match &join_fields_arg {
            Value::Array(items) => items.iter().map(py_str).collect(),
            _ => anyhow::bail!("join_fields must be an array"),
        };
        if join_fields.is_empty() {
            return fail("join_fields must be a non-empty list");
        }

        let src = Layer::new(ctx, src_cfg);
        let join = Layer::new(ctx, join_cfg);
        if let Some(field) = join_fields.iter().find(|field| !join.filter_fields.contains(*field)) {
            return fail(format!("join_field not allowed: {field}"));
        }

        let limit = clamped(args, "limit", 50, 1, 200);
        let src_filters = filters_arg_strict(args, "source_filters")?;

        let src_geom = src.geom("a.");
        let src_4326 = src.geom_4326("a.");
        let join_4326 = join.geom_4326("j.");

        let mut params = Vec::new();
        let mut src_where = vec![format!("{src_geom} IS NOT NULL")];
        if let Some(bbox) = bbox_of(args.get("bbox"))? {
            push_bbox(&src_geom, src.srid, bbox, &mut src_where, &mut params);
        }
        if let Err(error) = FilterSql::new("a.", "source_filters field not allowed").raw_values().apply(
            &src_filters,
            &src.filter_fields,
            &mut src_where,
            &mut params,
        ) {
            return fail(error);
        }

        let src_select_sql = std::iter::once(&src.id_col)
            .chain(src.fields.iter())
            .map(|f| format!("a.{}", quote_col(f)))
            .collect::<Vec<_>>()
            .join(", ");
        let join_select_sql = join_fields
            .iter()
            .map(|f| format!("j.{} AS {}", quote_col(f), quote_col(&format!("join_{f}"))))
            .collect::<Vec<_>>()
            .join(", ");
        let centroid_sql = format!(
            "ST_X(ST_Centroid({src_4326}))::float AS centroid_lon, \
             ST_Y(ST_Centroid({src_4326}))::float AS centroid_lat"
        );
        let src_where_sql = src_where.join(" AND ");
        let (src_table, join_table, join_qgeom) = (&src.table, &join.table, &join.qgeom);

        let sql = if join_type == "contains" {
            format!(
                "SELECT {src_select_sql}, {centroid_sql}, {join_select_sql}
                 FROM {src_table} a
                 LEFT JOIN {join_table} j
                     ON ST_Within({src_4326}, {join_4326})
                     AND j.{join_qgeom} IS NOT NULL
                 WHERE {src_where_sql}
                 LIMIT %s"
            )
        } else {
            // nearest: LATERAL with the <-> operator (geometry, not geography).
            // No aliases inside: the outer SELECT reads j.<field> and renames
            // it to join_<field>.
            let join_fields_lateral = join_fields.iter().map(|f| quote_col(f)).collect::<Vec<_>>().join(", ");
            format!(
                "SELECT {src_select_sql}, {centroid_sql}, {join_select_sql},
                        ST_Distance({src_4326}::geography, {join_4326}::geography)::float AS join_distance_m
                 FROM {src_table} a
                 LEFT JOIN LATERAL (
                     SELECT {join_fields_lateral},
                            {join_qgeom}
                     FROM {join_table}
                     WHERE {join_qgeom} IS NOT NULL
                     ORDER BY {src_geom} <-> {join_qgeom}
                     LIMIT 1
                 ) j ON true
                 WHERE {src_where_sql}
                 LIMIT %s"
            )
        };
        params.push(P::Int(limit));

        let mut conn = ctx.gis(&[&src.cfg, &join.cfg]).await?;
        let items = conn.fetch_all(&sql, &params).await?;

        Ok(ToolResult::ok(json!({
            "source_layer": src_name,
            "join_layer": join_name,
            "join_type": join_type,
            "join_fields": join_fields_arg,
            "limit": limit,
            "count_total": items.len(),
            "items": items,
        })))
    }
}
