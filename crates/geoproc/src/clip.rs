//! `spatial.clip`: clips the features of a layer to the geometry of a feature
//! of another layer (or to a bbox) and returns the exact intersected geometry.

use async_trait::async_trait;
use geoagents_common::gis::{geom_to_4326, quote_col, P};
use geoagents_common::util::{arg_str, truthy};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult};
use serde_json::{json, Value};

use crate::helpers::{bbox_of, bbox_schema, clamped, concat, fail, filters_arg_strict, raw, FilterSql, Layer};

pub struct SpatialClipTool;

#[async_trait]
impl Tool for SpatialClipTool {
    fn name(&self) -> &'static str {
        "spatial.clip"
    }

    fn description(&self) -> &'static str {
        "Clips the features of source_layer to the geometry of a specific feature \
         of clip_layer (or to a bbox). Returns the exact intersected geometry (ST_Intersection), \
         not the whole feature. Ideal for precise overlap analysis."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "source_layer": {
                    "type": "string",
                    "description": "Layer to clip.",
                },
                "clip_layer": {
                    "type": "string",
                    "description": "Layer that provides the clip geometry.",
                },
                "clip_id": {
                    "description": "ID of the clip_layer feature used as the clip geometry.",
                },
                "bbox": bbox_schema("Alternative to clip_layer+clip_id: clip by WGS84 bbox."),
                "source_filters": {"type": "object"},
                "include_geom": {
                    "type": "boolean",
                    "description": "If true, includes the clipped geometry (GeoJSON). Default true.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of clipped features to return (1-200, default 50).",
                },
            },
            "required": ["source_layer"],
        })
    }

    async fn invoke(&self, ctx: &Ctx, args: &JsonMap) -> anyhow::Result<ToolResult> {
        let src_name = arg_str(args, "source_layer");
        if src_name.is_empty() {
            return fail("source_layer is required");
        }
        let clip_layer_name = arg_str(args, "clip_layer");
        let clip_id = raw(args, "clip_id");
        let bbox_arg = raw(args, "bbox");

        if clip_layer_name.is_empty() && !truthy(&bbox_arg) {
            return fail("Either clip_layer+clip_id or bbox is required");
        }
        if !clip_layer_name.is_empty() && !truthy(&clip_id) {
            return fail("clip_id is required when clip_layer is provided");
        }

        let Some(src_cfg) = ctx.layer_cfg(&src_name) else {
            return fail(format!("Unknown source_layer: {src_name}"));
        };
        let clip = if clip_layer_name.is_empty() {
            None
        } else {
            match ctx.layer_cfg(&clip_layer_name) {
                Some(cfg) => Some(Layer::new(ctx, cfg)),
                None => return fail(format!("Unknown clip_layer: {clip_layer_name}")),
            }
        };

        // The value is returned as it came; missing means true.
        let include_geom = args.get("include_geom").cloned().unwrap_or(Value::Bool(true));
        let limit = clamped(args, "limit", 50, 1, 200);
        let src_filters = filters_arg_strict(args, "source_filters")?;

        let src = Layer::new(ctx, src_cfg);
        let src_4326 = src.geom_4326("a.");

        // The clip geometry is always a one-row "clip" subquery, so the SQL is
        // the same in both modes and the parameters follow its order:
        // clip subquery (JOIN) → source filters (WHERE) → LIMIT.
        let (clip_subquery, clip_params) = match &clip {
            Some(clip) => (
                format!(
                    "(SELECT {} AS geom FROM {} WHERE {} = %s LIMIT 1)",
                    geom_to_4326(&clip.qgeom, clip.srid),
                    clip.table,
                    clip.qid()
                ),
                vec![P::from_json(&clip_id)],
            ),
            None => {
                let bbox = bbox_of(Some(&bbox_arg))?.unwrap_or_default();
                (
                    "(SELECT ST_MakeEnvelope(%s, %s, %s, %s, 4326) AS geom)".to_string(),
                    bbox.iter().map(|side| P::Float(*side)).collect(),
                )
            }
        };

        let mut src_where = vec![format!("{} IS NOT NULL", src.geom("a."))];
        let mut where_params = Vec::new();
        if let Err(error) = FilterSql::new("a.", "source_filters field not allowed").raw_values().apply(
            &src_filters,
            &src.filter_fields,
            &mut src_where,
            &mut where_params,
        ) {
            return fail(error);
        }

        let src_select_sql = std::iter::once(&src.id_col)
            .chain(src.fields.iter())
            .map(|f| format!("a.{}", quote_col(f)))
            .collect::<Vec<_>>()
            .join(", ");
        let intersection_expr = format!("ST_Intersection({src_4326}, clip.geom)");
        let geom_sql = if truthy(&include_geom) {
            format!(", ST_AsGeoJSON({intersection_expr}) AS clipped_geom")
        } else {
            String::new()
        };
        let where_sql = src_where.join(" AND ");

        let sql = format!(
            "SELECT {src_select_sql},
                    ST_Area({intersection_expr}::geography)::float AS clipped_area_m2,
                    ST_Length({intersection_expr}::geography)::float AS clipped_length_m
                    {geom_sql}
             FROM {src_table} a
             JOIN {clip_subquery} clip ON ST_Intersects({src_4326}, clip.geom)
             WHERE {where_sql}
               AND NOT ST_IsEmpty({intersection_expr})
             LIMIT %s",
            src_table = src.table,
        );
        let params = concat(&[&clip_params, &where_params, &[P::Int(limit)]]);

        let mut layers = vec![&src.cfg];
        if let Some(clip) = &clip {
            layers.push(&clip.cfg);
        }
        let mut conn = ctx.gis(&layers).await?;
        let items = conn.fetch_all(&sql, &params).await?;

        Ok(ToolResult::ok(json!({
            "source_layer": src_name,
            "clip_layer": if clip_layer_name.is_empty() { Value::Null } else { Value::String(clip_layer_name) },
            "clip_id": clip_id,
            "bbox": bbox_arg,
            "include_geom": include_geom,
            "count_total": items.len(),
            "items": items,
        })))
    }
}
