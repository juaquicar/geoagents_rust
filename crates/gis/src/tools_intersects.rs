//! `spatial.intersects`: pairs of intersecting features between two layers.

use anyhow::{anyhow, Result};
use async_trait::async_trait;
use geoagents_common::gis::{
    bbox_in_layer_srid, geom_to_4326, get_layer_srid, layer_geom_col, layer_id_col, quote_col,
};
use geoagents_common::util::{arg_bool, arg_f64, arg_i64, arg_str, str_list};
use geoagents_common::{Ctx, JsonMap, Tool, ToolResult, P};
use serde_json::{json, Value};

use crate::support::{
    bbox_schema, filter_fields, filters_arg, first_disallowed, is_scalar, rows_json, truncate_geojson, Bbox,
};

pub struct SpatialIntersectsTool;

/// `alias."id" AS <side>_id, alias."f" AS <side>_f, ...`.
fn side_select(alias: &str, side: &str, id_col: &str, fields: &[String]) -> String {
    std::iter::once(format!("{alias}.{} AS {side}_id", quote_col(id_col)))
        .chain(fields.iter().map(|f| format!("{alias}.{} AS {side}_{f}", quote_col(f))))
        .collect::<Vec<_>>()
        .join(", ")
}

#[async_trait]
impl Tool for SpatialIntersectsTool {
    fn name(&self) -> &'static str {
        "spatial.intersects"
    }

    fn description(&self) -> &'static str {
        "Returns pairs of intersecting features between two configured layers within a bbox."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "source_layer": {"type": "string"},
                "target_layer": {"type": "string"},
                "bbox": bbox_schema(),
                "limit": {"type": "integer"},
                "offset": {"type": "integer"},
                "include_geom": {"type": "boolean"},
                "simplify_meters": {"type": "number"},
                "source_filters": {"type": "object"},
                "target_filters": {"type": "object"},
            },
            "required": ["source_layer", "target_layer", "bbox"],
        })
    }

    async fn invoke(&self, ctx: &Ctx, args: &JsonMap) -> Result<ToolResult> {
        let source_name = arg_str(args, "source_layer");
        let target_name = arg_str(args, "target_layer");
        if source_name.is_empty() || target_name.is_empty() {
            return Ok(ToolResult::err("source_layer and target_layer are required"));
        }

        let Some(source) = ctx.layer_cfg(&source_name) else {
            return Ok(ToolResult::err(format!("Unknown source_layer: {source_name}")));
        };
        let Some(target) = ctx.layer_cfg(&target_name) else {
            return Ok(ToolResult::err(format!("Unknown target_layer: {target_name}")));
        };

        let bbox = Bbox::parse(args.get("bbox").ok_or_else(|| anyhow!("'bbox'"))?)?;
        let limit = arg_i64(args, "limit", 50).clamp(1, 200);
        let offset = arg_i64(args, "offset", 0).max(0);
        let include_geom = arg_bool(args, "include_geom");
        let simplify_meters = arg_f64(args, "simplify_meters", 0.0).clamp(0.0, 50.0);

        let source_filters = match filters_arg(args, "source_filters") {
            Ok(filters) => filters,
            Err(error) => return Ok(ToolResult::err(error)),
        };
        let target_filters = match filters_arg(args, "target_filters") {
            Ok(filters) => filters,
            Err(error) => return Ok(ToolResult::err(error)),
        };

        let s_table = ctx.qualified_table(&source);
        let s_srid = get_layer_srid(&source);
        let t_table = ctx.qualified_table(&target);
        let t_srid = get_layer_srid(&target);

        let qs_geom = quote_col(layer_geom_col(&source));
        let qt_geom = quote_col(layer_geom_col(&target));
        let s_geom4326 = geom_to_4326(&format!("s.{qs_geom}"), s_srid);
        let t_geom4326 = geom_to_4326(&format!("t.{qt_geom}"), t_srid);

        if let Some(key) = first_disallowed(&source_filters, &filter_fields(&source)) {
            return Ok(ToolResult::err(format!("source filter not allowed: {key}")));
        }
        if let Some(key) = first_disallowed(&target_filters, &filter_fields(&target)) {
            return Ok(ToolResult::err(format!("target filter not allowed: {key}")));
        }

        let mut source_where = vec![
            format!("s.{qs_geom} IS NOT NULL"),
            format!("ST_Intersects(s.{qs_geom}, {})", bbox_in_layer_srid(s_srid)),
        ];
        let mut target_where = vec![
            format!("t.{qt_geom} IS NOT NULL"),
            format!("ST_Intersects(t.{qt_geom}, {})", bbox_in_layer_srid(t_srid)),
        ];
        let mut source_filter_params: Vec<P> = Vec::new();
        let mut target_filter_params: Vec<P> = Vec::new();

        for (key, value) in &source_filters {
            if !is_scalar(value) {
                return Ok(ToolResult::err(format!("source filter value for '{key}' must be a scalar")));
            }
            source_where.push(format!("s.{} = %s", quote_col(key)));
            source_filter_params.push(P::from_json(value));
        }
        for (key, value) in &target_filters {
            if !is_scalar(value) {
                return Ok(ToolResult::err(format!("target filter value for '{key}' must be a scalar")));
            }
            target_where.push(format!("t.{} = %s", quote_col(key)));
            target_filter_params.push(P::from_json(value));
        }

        let from_sql = format!(
            "FROM {s_table} s JOIN {t_table} t ON ST_Intersects(s.{qs_geom}, t.{qt_geom}) \
             WHERE {} AND {}",
            source_where.join(" AND "),
            target_where.join(" AND "),
        );

        // Intersection in 4326, for the metrics and the GeoJSON.
        let intersection_4326 = format!("ST_Transform(ST_Intersection(s.{qs_geom}, t.{qt_geom}), 4326)");

        let mut geom_params: Vec<P> = Vec::new();
        let geojson_sql = if !include_geom {
            String::new()
        } else if simplify_meters > 0.0 {
            geom_params.push(P::Float(simplify_meters));
            format!(
                ", ST_AsGeoJSON(ST_Transform(ST_SimplifyPreserveTopology(\
                 ST_Transform(ST_Intersection(s.{qs_geom}, t.{qt_geom}), 3857), %s), 4326)) \
                 AS intersection_geojson"
            )
        } else {
            format!(", ST_AsGeoJSON({intersection_4326}) AS intersection_geojson")
        };

        let count_sql = format!("SELECT COUNT(*)::int {from_sql}");
        let items_sql = format!(
            "SELECT {s_select}, {t_select}, \
             ST_X(ST_Centroid({s_geom4326}))::float AS source_lon, \
             ST_Y(ST_Centroid({s_geom4326}))::float AS source_lat, \
             ST_X(ST_Centroid({t_geom4326}))::float AS target_lon, \
             ST_Y(ST_Centroid({t_geom4326}))::float AS target_lat, \
             GeometryType({intersection_4326}) AS intersection_geom_type, \
             CASE WHEN ST_Dimension({intersection_4326}) = 1 \
                  THEN ST_Length({intersection_4326}::geography)::float \
                  ELSE 0::float END AS intersection_length_m, \
             CASE WHEN ST_Dimension({intersection_4326}) = 2 \
                  THEN ST_Area({intersection_4326}::geography)::float \
                  ELSE 0::float END AS intersection_area_m2 \
             {geojson_sql} {from_sql} LIMIT %s OFFSET %s",
            s_select = side_select("s", "source", layer_id_col(&source), &str_list(source.get("fields"))),
            t_select = side_select("t", "target", layer_id_col(&target), &str_list(target.get("fields"))),
        );

        // Order in the SQL: WHERE of the source (bbox, filters), then WHERE
        // of the target (bbox, filters).
        let mut where_params = bbox.params();
        where_params.extend(source_filter_params);
        where_params.extend(bbox.params());
        where_params.extend(target_filter_params);

        let mut items_params = geom_params;
        items_params.extend(where_params.iter().cloned());
        items_params.push(P::Int(limit));
        items_params.push(P::Int(offset));

        let mut conn = ctx.gis(&[&source, &target]).await?;
        let count_total = conn.fetch_value(&count_sql, &where_params).await?;
        let mut items = conn.fetch_all(&items_sql, &items_params).await?;
        drop(conn);

        if include_geom {
            truncate_geojson(&mut items, "intersection_geojson");
        }

        Ok(ToolResult::ok(json!({
            "source_layer": source_name,
            "target_layer": target_name,
            "bbox": bbox.to_json(),
            "source_filters": source_filters,
            "target_filters": target_filters,
            "limit": limit,
            "offset": offset,
            "count_total": count_total,
            "items": rows_json(items),
            "include_geom": include_geom,
            "simplify_meters": simplify_meters,
        })))
    }
}
