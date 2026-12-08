//! `spatial.grid_stats`: splits a bbox into a regular grid and counts (or
//! aggregates) the features of a layer per cell.

use async_trait::async_trait;
use geoagents_common::gis::quote_col;
use geoagents_common::util::{arg_f64, arg_str, num};
use geoagents_common::{params, Ctx, JsonMap, Tool, ToolResult};
use serde_json::{json, Value};

use crate::helpers::{bbox_of, bbox_schema, concat, fail, filters_arg, py_round, FilterSql, Layer};

const MAX_CELLS: i64 = 10_000;

/// Columns and rows of the grid for a cell size, bounded to `MAX_CELLS`
/// cells in total. Approximate: 1° of latitude ≈ 111,320 m.
fn grid_size(west: f64, south: f64, east: f64, north: f64, cell_size_m: f64) -> (i64, i64) {
    let mid_lat = (south + north) / 2.0;
    let deg_per_m_lat = 1.0 / 111_320.0;
    let deg_per_m_lon = 1.0 / (111_320.0 * mid_lat.to_radians().cos().max(0.001));

    let mut cols = py_round((east - west) / (cell_size_m * deg_per_m_lon)).max(1);
    let mut rows = py_round((north - south) / (cell_size_m * deg_per_m_lat)).max(1);
    let cells = cols.saturating_mul(rows);
    if cells > MAX_CELLS {
        let factor = (cells as f64 / MAX_CELLS as f64).sqrt();
        cols = py_round(cols as f64 / factor).max(1);
        rows = py_round(rows as f64 / factor).max(1);
    }
    (cols, rows)
}

pub struct SpatialGridStatsTool;

#[async_trait]
impl Tool for SpatialGridStatsTool {
    fn name(&self) -> &'static str {
        "spatial.grid_stats"
    }

    fn description(&self) -> &'static str {
        "Splits the bbox into a regular grid of cells and counts (or aggregates) \
         features of a layer per cell. Returns only the cells that contain features. \
         Ideal for density analysis, heat maps and spatial distribution."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "layer": {"type": "string"},
                "bbox": bbox_schema("Analysis area (WGS84). Required."),
                "cell_size_m": {
                    "type": "number",
                    "description": "Cell size in meters. Default 100. Minimum 10.",
                },
                "filters": {"type": "object"},
                "agg_field": {
                    "type": "string",
                    "description": "Numeric field to compute SUM per cell in addition to COUNT.",
                },
            },
            "required": ["layer", "bbox"],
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
        let Some([west, south, east, north]) = bbox_of(args.get("bbox"))? else {
            return fail("bbox is required");
        };

        let cell_size_m = arg_f64(args, "cell_size_m", 100.0).max(10.0);
        let agg_field = Some(arg_str(args, "agg_field")).filter(|field| !field.is_empty());
        let Some(filters) = filters_arg(args, "filters") else {
            return fail("filters must be an object");
        };

        let layer = Layer::new(ctx, cfg);
        if let Some(field) = &agg_field {
            if !layer.all_fields().contains(field) {
                return fail(format!("agg_field not in layer fields: {field}"));
            }
        }

        let (cols, rows) = grid_size(west, south, east, north, cell_size_m);
        let qgeom = &layer.qgeom;
        let geom_4326 = layer.geom_4326("");

        // Conditions on the features. Here the id column is not filterable
        // unless the layer declares it.
        let mut feat_where = vec![format!("{qgeom} IS NOT NULL")];
        let mut params = Vec::new();
        if let Err(error) = FilterSql::new("", "filter not allowed").apply(
            &filters,
            &layer.declared_filter_fields,
            &mut feat_where,
            &mut params,
        ) {
            return fail(error);
        }
        let feat_where_sql = feat_where.join(" AND ");

        let agg_select = match &agg_field {
            Some(field) => format!(", SUM({}) AS agg_sum", quote_col(field)),
            None => String::new(),
        };
        let qid = layer.qid();

        let sql = format!(
            "WITH grid AS (
                 SELECT
                     i, j,
                     ST_MakeEnvelope(
                         %s + i * (%s - %s) / %s::float,
                         %s + j * (%s - %s) / %s::float,
                         %s + (i + 1) * (%s - %s) / %s::float,
                         %s + (j + 1) * (%s - %s) / %s::float,
                         4326
                     ) AS cell_geom
                 FROM generate_series(0, %s - 1) i,
                      generate_series(0, %s - 1) j
             )
             SELECT
                 g.i AS col,
                 g.j AS row,
                 COUNT(f.{qid})::int AS count
                 {agg_select},
                 ST_AsGeoJSON(g.cell_geom) AS cell_geom_json
             FROM grid g
             LEFT JOIN {table} f
                 ON f.{qgeom} IS NOT NULL
                 AND ST_Intersects({geom_4326}, g.cell_geom)
                 AND {feat_where_sql}
             GROUP BY g.i, g.j, g.cell_geom
             HAVING COUNT(f.{qid}) > 0
             ORDER BY count DESC",
            table = layer.table,
        );

        let grid_params = params![
            west, east, west, cols, // x min
            south, north, south, rows, // y min
            west, east, west, cols, // x max
            south, north, south, rows, // y max
            cols, rows,
        ];

        let mut conn = ctx.gis(&[&layer.cfg]).await?;
        let cells = conn.fetch_all(&sql, &concat(&[&grid_params, &params])).await?;

        Ok(ToolResult::ok(json!({
            "layer": layer_name,
            "bbox": {"west": num(west), "south": num(south), "east": num(east), "north": num(north)},
            "cell_size_m": num(cell_size_m),
            "grid_cols": cols,
            "grid_rows": rows,
            "non_empty_cells": cells.len(),
            "agg_field": agg_field,
            "cells": cells,
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_follows_the_cell_size() {
        // 0.01° x 0.01° at latitude 37: ≈ 889 x 1113 m.
        assert_eq!(grid_size(-6.005, 36.995, -5.995, 37.005, 100.0), (9, 11));
        assert_eq!(grid_size(-6.005, 36.995, -5.995, 37.005, 10.0), (89, 111));
        // A degenerate bbox still has one cell.
        assert_eq!(grid_size(-6.0, 37.0, -6.0, 37.0, 100.0), (1, 1));
    }

    #[test]
    fn grid_is_bounded() {
        let (cols, rows) = grid_size(-7.0, 36.0, -5.0, 38.0, 10.0);
        assert!(cols * rows <= MAX_CELLS + cols + rows, "{cols} x {rows}");
        assert!(cols > 1 && rows > 1);
    }
}
