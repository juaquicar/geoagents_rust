//! Inspection of GIS databases: connection probe and layer catalog of an
//! agent. Port of agents_gis/inspect.py.
//!
//! Used when an agent is saved (auto-inspect), from the viewer (connection
//! test) and from the `inspect_remote_gis` command.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use anyhow::{anyhow, Result};
use geoagents_common::gis::{connect_once, quote_col};
use geoagents_common::models::Agent;
use geoagents_common::util::{as_i64, truthy};
use geoagents_common::{params, GisConn, JsonMap, Settings};
use serde_json::{json, Value};

use crate::support::py_str;

/// Column types that are not attributes of a layer.
const SKIP_TYPES: [&str; 7] = ["geometry", "geography", "bytea", "oid", "xid", "cid", "tid"];

const SYSTEM_COLS: [&str; 6] = ["tableoid", "cmax", "xmax", "cmin", "xmin", "ctid"];

const TEXT_TYPES: [&str; 3] = ["character varying", "text", "character"];

/// Text columns sampled per table.
const VALUES_MAX_COLUMNS: usize = 15;
/// Rows looked at per column.
const VALUES_SCAN_ROWS: i64 = 5000;
/// With more distinct values a column is not a category.
const VALUES_MAX_DISTINCT: usize = 12;
const VALUES_MAX_LENGTH: usize = 40;

/// `geometry_kind` (point | line | polygon) of a PostGIS geometry type.
/// Unknown and generic types count as points.
pub fn infer_geometry_kind(geom_type: &str) -> &'static str {
    match geom_type.to_lowercase().as_str() {
        "linestring" | "multilinestring" | "linestringz" | "multilinestringz" => "line",
        "polygon" | "multipolygon" => "polygon",
        _ => "point",
    }
}

/// Id column among `[{name, data_type}]`: a usual name, else the first
/// integer column, else `id`.
pub fn infer_id_col(columns: &[Value]) -> String {
    let name = |col: &Value| col.get("name").and_then(Value::as_str).unwrap_or("").to_string();
    let data_type = |col: &Value| col.get("data_type").and_then(Value::as_str).unwrap_or("").to_string();

    if let Some(col) = columns
        .iter()
        .find(|c| ["id", "gid", "ogc_fid", "objectid", "fid"].contains(&name(c).as_str()))
    {
        return name(col);
    }
    if let Some(col) = columns
        .iter()
        .find(|c| ["integer", "bigint", "smallint", "serial", "bigserial"].contains(&data_type(c).as_str()))
    {
        return name(col);
    }
    "id".to_string()
}

fn text(row: &JsonMap, key: &str) -> String {
    row.get(key).and_then(Value::as_str).unwrap_or("").to_string()
}

/// Geometry tables of a schema: `[{schema, table_name, geom_col, geom_type, srid}]`.
async fn inspect_tables(conn: &mut GisConn, schema: &str) -> Result<Vec<JsonMap>> {
    Ok(conn
        .fetch_all(
            "SELECT f_table_schema::text AS schema, f_table_name::text AS table_name, \
                    f_geometry_column::text AS geom_col, type::text AS geom_type, srid \
             FROM geometry_columns \
             WHERE f_table_schema = %s \
             ORDER BY f_table_name",
            &params![schema],
        )
        .await?)
}

/// Attribute columns of a table: `[{name, data_type}]`, without system and
/// geometry-like columns.
async fn inspect_columns(conn: &mut GisConn, schema: &str, table: &str) -> Result<Vec<Value>> {
    let rows = conn
        .fetch_all(
            "SELECT column_name::text AS name, data_type::text AS data_type \
             FROM information_schema.columns \
             WHERE table_schema = %s AND table_name = %s \
             ORDER BY ordinal_position",
            &params![schema, table],
        )
        .await?;
    Ok(rows
        .into_iter()
        .filter(|row| {
            !SYSTEM_COLS.contains(&text(row, "name").as_str())
                && !SKIP_TYPES.contains(&text(row, "data_type").to_lowercase().as_str())
        })
        .map(Value::Object)
        .collect())
}

/// Distinct values of the columns that work as a category (few values, all
/// short): `{column: [sorted values]}`. The planner needs them to write
/// filters that match the real data ("cto", not "CTO"). Only the first rows
/// of the table are looked at, so the cost does not depend on its size.
pub async fn sample_field_values(
    conn: &mut GisConn,
    schema: &str,
    table: &str,
    columns: &[String],
) -> Result<JsonMap> {
    let qualified = format!("{}.{}", quote_col(schema), quote_col(table));
    let mut values = JsonMap::new();
    for column in columns.iter().take(VALUES_MAX_COLUMNS) {
        let col = quote_col(column);
        let rows = conn
            .fetch_all(
                &format!(
                    "SELECT DISTINCT v FROM (SELECT {col}::text AS v FROM {qualified} \
                     WHERE {col} IS NOT NULL LIMIT %s) s LIMIT %s"
                ),
                &params![VALUES_SCAN_ROWS, VALUES_MAX_DISTINCT + 1],
            )
            .await?;
        let mut found: Vec<String> = rows.iter().map(|row| text(row, "v")).collect();
        let is_category = !found.is_empty()
            && found.len() <= VALUES_MAX_DISTINCT
            && found.iter().all(|v| v.chars().count() <= VALUES_MAX_LENGTH);
        if is_category {
            found.sort();
            values.insert(column.clone(), json!(found));
        }
    }
    Ok(values)
}

/// Trimmed, non-empty `str()` of the items of a list setting.
fn str_items(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
        .iter()
        .map(|item| py_str(item).trim().to_string())
        .filter(|item| !item.is_empty())
        .collect()
}

/// Schemas to inspect: `schemas` or, in old connections, `schema`.
pub fn connection_schemas(conn_cfg: &Value) -> Vec<String> {
    let mut schemas = str_items(conn_cfg.get("schemas"));
    if schemas.is_empty() {
        let schema = conn_cfg.get("schema").and_then(Value::as_str).unwrap_or("").trim();
        schemas = vec![if schema.is_empty() { "public" } else { schema }.to_string()];
    }
    let mut seen = HashSet::new();
    schemas.retain(|schema| seen.insert(schema.clone()));
    schemas
}

/// Chosen layers as {"schema.table"}, or None if all go in.
pub fn connection_tables(conn_cfg: &Value) -> Option<BTreeSet<String>> {
    let tables: BTreeSet<String> = str_items(conn_cfg.get("tables")).into_iter().collect();
    (!tables.is_empty()).then_some(tables)
}

/// Tests a connection and says what is in it: `{server_version, database,
/// postgis_version, schemas: [{name, tables: [...]}], table_count}`.
/// `conn_cfg` is a `gis_db_connections` entry (password plain or encrypted).
///
/// This is what the viewer shows to choose schemas and layers. Fails with
/// the database error when it cannot connect.
pub async fn probe_connection(settings: &Settings, conn_cfg: &Value) -> Result<Value> {
    let mut conn = connect_once(settings, conn_cfg).await?;

    // "18.1 (Ubuntu 18.1-1.pgdg24.04+2)" -> "18.1"
    let server_version = conn.fetch_value("SHOW server_version", &[]).await?;
    let server_version = server_version.as_str().unwrap_or("").split(' ').next().unwrap_or("").to_string();
    let database = conn.fetch_value("SELECT current_database()::text", &[]).await?;
    let postgis_version = conn
        .fetch_value("SELECT extversion::text FROM pg_extension WHERE extname = 'postgis'", &[])
        .await?;

    let mut schemas: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    if truthy(&postgis_version) {
        let rows = conn
            .fetch_all(
                "SELECT g.f_table_schema::text AS schema, g.f_table_name::text AS table_name, \
                        g.f_geometry_column::text AS geom_col, g.type::text AS geom_type, g.srid, \
                        c.reltuples::bigint AS estimated_rows, c.relkind::text AS relkind \
                 FROM geometry_columns g \
                 LEFT JOIN pg_namespace n ON n.nspname = g.f_table_schema \
                 LEFT JOIN pg_class c ON c.relnamespace = n.oid AND c.relname = g.f_table_name \
                 ORDER BY g.f_table_schema, g.f_table_name",
                &[],
            )
            .await?;
        for item in rows {
            let geom_type = text(&item, "geom_type");
            // reltuples is -1 in tables that were never analyzed.
            let estimated_rows = item.get("estimated_rows").and_then(as_i64).filter(|rows| *rows >= 0);
            schemas.entry(text(&item, "schema")).or_default().push(json!({
                "name": text(&item, "table_name"),
                "geom_col": text(&item, "geom_col"),
                "geom_type": if geom_type.is_empty() { "GEOMETRY" } else { geom_type.as_str() },
                "geometry_kind": infer_geometry_kind(&geom_type),
                "srid": item.get("srid").and_then(as_i64).unwrap_or(0),
                "estimated_rows": estimated_rows,
                "is_view": matches!(text(&item, "relkind").as_str(), "v" | "m"),
            }));
        }
    }
    drop(conn);

    let table_count: usize = schemas.values().map(Vec::len).sum();
    let schema_list: Vec<Value> =
        schemas.into_iter().map(|(name, tables)| json!({"name": name, "tables": tables})).collect();

    Ok(json!({
        "server_version": server_version,
        "database": database,
        "postgis_version": postgis_version,
        "schemas": schema_list,
        "table_count": table_count,
    }))
}

/// Inspects every GIS connection of the agent and returns its layer catalog.
///
/// From each connection, the schemas in `schemas` go in and, when there is a
/// `tables` list ("schema.table"), only those layers. Each entry carries
/// `_db_alias`, the connection it comes from. Fails if a connection fails.
pub async fn inspect_agent_gis(settings: &Settings, agent: &Agent) -> Result<Vec<Value>> {
    let mut catalog = Vec::new();
    let mut used_names: HashSet<String> = HashSet::new();

    for conn_cfg in agent.connections() {
        let conn_alias = conn_cfg.get("alias").and_then(Value::as_str).unwrap_or("default").to_string();
        let chosen_tables = connection_tables(conn_cfg);

        let mut conn = connect_once(settings, conn_cfg).await.map_err(|err| {
            let part = |key: &str| py_str(conn_cfg.get(key).unwrap_or(&Value::Null));
            anyhow!(
                "Error al conectar con '{conn_alias}' ({}:{}/{}): {err}",
                part("host"),
                part("port"),
                part("db_name"),
            )
        })?;

        for schema in connection_schemas(conn_cfg) {
            for tbl in inspect_tables(&mut conn, &schema).await? {
                let table_name = text(&tbl, "table_name");
                if chosen_tables.as_ref().is_some_and(|chosen| !chosen.contains(&format!("{schema}.{table_name}"))) {
                    continue;
                }
                let cols = inspect_columns(&mut conn, &schema, &table_name).await?;

                let geom_col = text(&tbl, "geom_col");
                let geom_type = match text(&tbl, "geom_type") {
                    empty if empty.is_empty() => "GEOMETRY".to_string(),
                    geom_type => geom_type,
                };
                let data_cols: Vec<Value> =
                    cols.iter().filter(|c| c["name"].as_str() != Some(geom_col.as_str())).cloned().collect();
                let id_col = infer_id_col(&data_cols);
                let fields: Vec<String> = data_cols
                    .iter()
                    .filter_map(|c| c["name"].as_str())
                    .filter(|name| *name != id_col)
                    .map(str::to_string)
                    .collect();

                // The layer is named after the table; if another one already
                // uses the name (same table in another schema or connection),
                // the schema goes in front, and the alias if it still clashes.
                let mut name = table_name.clone();
                if used_names.contains(&name) {
                    name = format!("{schema}_{table_name}");
                }
                if used_names.contains(&name) {
                    name = format!("{conn_alias}_{schema}_{table_name}");
                }
                used_names.insert(name.clone());

                let mut entry = json!({
                    "name": name,
                    "table": table_name,
                    "schema": schema,
                    "geom_col": geom_col,
                    "id_col": id_col,
                    "fields": fields,
                    "filter_fields": fields,
                    "geometry_kind": infer_geometry_kind(&geom_type),
                    "srid": tbl.get("srid").and_then(as_i64).filter(|srid| *srid != 0).unwrap_or(4326),
                    "geom_type": geom_type,
                    "_db_alias": conn_alias,
                });

                let text_cols: Vec<String> = cols
                    .iter()
                    .filter(|c| {
                        let data_type = c["data_type"].as_str().unwrap_or("").to_lowercase();
                        TEXT_TYPES.contains(&data_type.as_str())
                    })
                    .filter_map(|c| c["name"].as_str())
                    .filter(|name| fields.iter().any(|f| f == name))
                    .map(str::to_string)
                    .collect();
                // Sampling is a help: if it fails (permissions, odd types) the
                // catalog is generated all the same, without values.
                let field_values =
                    sample_field_values(&mut conn, &schema, &table_name, &text_cols).await.unwrap_or_default();
                if !field_values.is_empty() {
                    entry["field_values"] = Value::Object(field_values);
                }

                catalog.push(entry);
            }
        }
    }

    Ok(catalog)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_kind_by_type() {
        assert_eq!(infer_geometry_kind("POINT"), "point");
        assert_eq!(infer_geometry_kind("MULTIPOINT"), "point");
        assert_eq!(infer_geometry_kind("LINESTRING"), "line");
        assert_eq!(infer_geometry_kind("MULTILINESTRING"), "line");
        assert_eq!(infer_geometry_kind("LINESTRINGZ"), "line");
        assert_eq!(infer_geometry_kind("POLYGON"), "polygon");
        assert_eq!(infer_geometry_kind("MULTIPOLYGON"), "polygon");
        assert_eq!(infer_geometry_kind(""), "point");
        assert_eq!(infer_geometry_kind("UNKNOWN_TYPE"), "point");
    }

    #[test]
    fn id_column_inference() {
        let cols = |v: Value| v.as_array().unwrap().clone();
        assert_eq!(
            infer_id_col(&cols(json!([{"name": "gid", "data_type": "integer"}, {"name": "name", "data_type": "text"}]))),
            "gid"
        );
        assert_eq!(
            infer_id_col(&cols(json!([{"name": "name", "data_type": "text"}, {"name": "fk_id", "data_type": "integer"}]))),
            "fk_id"
        );
        assert_eq!(infer_id_col(&cols(json!([{"name": "name", "data_type": "text"}]))), "id");
    }

    #[test]
    fn schemas_and_tables_of_a_connection() {
        assert_eq!(connection_schemas(&json!({})), vec!["public"]);
        assert_eq!(connection_schemas(&json!({"schema": " planex "})), vec!["planex"]);
        assert_eq!(connection_schemas(&json!({"schema": "", "schemas": []})), vec!["public"]);
        assert_eq!(
            connection_schemas(&json!({"schema": "x", "schemas": ["b", " a ", "", "b"]})),
            vec!["b", "a"]
        );
        assert_eq!(connection_tables(&json!({})), None);
        assert_eq!(connection_tables(&json!({"tables": [" ", ""]})), None);
        assert_eq!(
            connection_tables(&json!({"tables": ["net.cables", " city.nodes "]})),
            Some(["city.nodes".to_string(), "net.cables".to_string()].into_iter().collect())
        );
    }
}
