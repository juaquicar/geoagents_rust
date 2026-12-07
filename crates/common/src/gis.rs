//! Access to the GIS databases (PostGIS) where the layers live.
//!
//! Which database a query goes to depends on the context:
//!
//! 1. An agent with `gis_db_connections`: the connection the layer points to
//!    (`_db_alias`), or the one marked `is_default` (or the first).
//! 2. Otherwise, the global one: `AGENTS_GIS_DB_ALIAS` (`default` = GeoAgents
//!    own database, `gis_remote` = `GIS_REMOTE_DB_*`).
//!
//! GIS sessions are read-only and have a statement timeout (session guards).
//! Tools only run SELECTs.
//!
//! SQL is written with `%s` placeholders and the values are rendered as SQL
//! literals on the client, as psycopg2 does: PostgreSQL then infers the type
//! of each value from its context (`"col" = '5'` works on text and on
//! integer columns alike), which typed bind parameters do not allow.

use std::collections::HashMap;
use std::str::FromStr;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::Value;
use sqlx::pool::PoolConnection;
use sqlx::postgres::{PgConnectOptions, PgConnection, PgPoolOptions, PgRow, PgSslMode};
use sqlx::{Column, ConnectOptions, PgPool, Postgres, Row, TypeInfo, ValueRef};

use crate::config::{DbConfig, Settings};
use crate::ctx::Ctx;
use crate::models::Agent;
use crate::secrets::decrypt;
use crate::JsonMap;

// ── Errors ─────────────────────────────────────────────────────────────────

/// Error of a GIS query. `code` is the SQLSTATE when PostgreSQL raised it
/// (`57014` = query cancelled by statement_timeout).
#[derive(Debug, Clone, thiserror::Error)]
#[error("{message}")]
pub struct GisError {
    pub message: String,
    pub code: Option<String>,
}

impl GisError {
    pub fn new(message: impl Into<String>) -> GisError {
        GisError { message: message.into(), code: None }
    }

    pub fn is_timeout(&self) -> bool {
        self.code.as_deref() == Some("57014")
    }
}

impl From<sqlx::Error> for GisError {
    fn from(err: sqlx::Error) -> GisError {
        match &err {
            sqlx::Error::Database(db) => GisError {
                message: db.message().to_string(),
                code: db.code().map(|code| code.to_string()),
            },
            _ => GisError { message: err.to_string(), code: None },
        }
    }
}

// ── Parameters ─────────────────────────────────────────────────────────────

/// A query parameter, rendered as a SQL literal in place of a `%s`.
#[derive(Debug, Clone, PartialEq)]
pub enum P {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
    /// Rendered as `ARRAY[...]` (`'{}'` when empty), for `= ANY(%s)`.
    List(Vec<P>),
}

impl P {
    /// JSON scalar or array as a parameter. Objects go as their JSON text.
    pub fn from_json(value: &Value) -> P {
        match value {
            Value::Null => P::Null,
            Value::Bool(b) => P::Bool(*b),
            Value::Number(n) => match n.as_i64() {
                Some(i) => P::Int(i),
                None => P::Float(n.as_f64().unwrap_or(f64::NAN)),
            },
            Value::String(s) => P::Text(s.clone()),
            Value::Array(items) => P::List(items.iter().map(P::from_json).collect()),
            Value::Object(_) => P::Text(value.to_string()),
        }
    }

    fn render(&self, out: &mut String) -> Result<(), GisError> {
        match self {
            P::Null => out.push_str("NULL"),
            P::Bool(true) => out.push_str("true"),
            P::Bool(false) => out.push_str("false"),
            P::Int(i) => {
                // A leading space keeps "- -5" from becoming a "--" comment.
                if *i < 0 {
                    out.push(' ');
                }
                out.push_str(&i.to_string());
            }
            P::Float(f) => {
                if f.is_nan() {
                    out.push_str("'NaN'::float8");
                } else if f.is_infinite() {
                    out.push_str(if *f > 0.0 { "'Infinity'::float8" } else { "'-Infinity'::float8" });
                } else {
                    if *f < 0.0 {
                        out.push(' ');
                    }
                    out.push_str(&format!("{f:?}"));
                }
            }
            P::Text(s) => quote_literal(s, out)?,
            P::List(items) => {
                if items.is_empty() {
                    out.push_str("'{}'");
                } else {
                    out.push_str("ARRAY[");
                    for (i, item) in items.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        item.render(out)?;
                    }
                    out.push(']');
                }
            }
        }
        Ok(())
    }
}

macro_rules! p_from {
    ($($t:ty => $variant:ident as $cast:ty),* $(,)?) => {
        $(impl From<$t> for P { fn from(v: $t) -> P { P::$variant(v as $cast) } })*
    };
}
p_from!(i64 => Int as i64, i32 => Int as i64, u32 => Int as i64, usize => Int as i64,
        f64 => Float as f64, f32 => Float as f64);

impl From<bool> for P {
    fn from(v: bool) -> P {
        P::Bool(v)
    }
}
impl From<&str> for P {
    fn from(v: &str) -> P {
        P::Text(v.to_string())
    }
}
impl From<String> for P {
    fn from(v: String) -> P {
        P::Text(v)
    }
}
impl From<&String> for P {
    fn from(v: &String) -> P {
        P::Text(v.clone())
    }
}
impl From<&Value> for P {
    fn from(v: &Value) -> P {
        P::from_json(v)
    }
}
impl<T: Into<P>> From<Option<T>> for P {
    fn from(v: Option<T>) -> P {
        v.map(Into::into).unwrap_or(P::Null)
    }
}
impl<T: Into<P>> From<Vec<T>> for P {
    fn from(v: Vec<T>) -> P {
        P::List(v.into_iter().map(Into::into).collect())
    }
}

/// Builds a `Vec<P>` from values of mixed types: `params![west, "name", 5]`.
#[macro_export]
macro_rules! params {
    ($($value:expr),* $(,)?) => {
        vec![$($crate::gis::P::from($value)),*]
    };
}

/// SQL string literal. Single quotes are doubled; with a backslash the
/// literal uses the `E''` syntax, so the result does not depend on
/// `standard_conforming_strings`.
fn quote_literal(text: &str, out: &mut String) -> Result<(), GisError> {
    if text.contains('\0') {
        return Err(GisError::new("a string parameter cannot contain NUL characters"));
    }
    if text.contains('\\') {
        out.push_str(" E'");
        for ch in text.chars() {
            match ch {
                '\'' => out.push_str("''"),
                '\\' => out.push_str("\\\\"),
                other => out.push(other),
            }
        }
    } else {
        out.push('\'');
        for ch in text.chars() {
            if ch == '\'' {
                out.push_str("''");
            } else {
                out.push(ch);
            }
        }
    }
    out.push('\'');
    Ok(())
}

/// Replaces each `%s` of the SQL with the literal of its parameter. `%%` is a
/// literal percent sign. The number of placeholders must match.
pub fn interpolate(sql: &str, params: &[P]) -> Result<String, GisError> {
    let mut out = String::with_capacity(sql.len() + params.len() * 8);
    let mut next = 0usize;
    let mut chars = sql.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '%' {
            out.push(ch);
            continue;
        }
        match chars.peek() {
            Some('s') => {
                chars.next();
                let param = params.get(next).ok_or_else(|| {
                    GisError::new(format!("SQL has more placeholders than parameters ({})", params.len()))
                })?;
                param.render(&mut out)?;
                next += 1;
            }
            Some('%') => {
                chars.next();
                out.push('%');
            }
            _ => out.push('%'),
        }
    }
    if next != params.len() {
        return Err(GisError::new(format!(
            "SQL has {next} placeholders but {} parameters were given",
            params.len()
        )));
    }
    Ok(out)
}

// ── Rows → JSON ────────────────────────────────────────────────────────────

fn iso_naive(dt: &chrono::NaiveDateTime) -> String {
    // Python isoformat(): microseconds only when they are not zero.
    if dt.and_utc().timestamp_subsec_micros() == 0 {
        dt.format("%Y-%m-%dT%H:%M:%S").to_string()
    } else {
        dt.format("%Y-%m-%dT%H:%M:%S%.6f").to_string()
    }
}

fn cell_to_json(row: &PgRow, i: usize) -> Value {
    use rust_decimal::prelude::ToPrimitive;

    let Ok(raw) = row.try_get_raw(i) else { return Value::Null };
    if raw.is_null() {
        return Value::Null;
    }
    let type_name = row.column(i).type_info().name().to_string();

    fn list<T, F: Fn(T) -> Value>(items: Vec<Option<T>>, f: F) -> Value {
        Value::Array(items.into_iter().map(|item| item.map(&f).unwrap_or(Value::Null)).collect())
    }
    let num = crate::util::num;

    let value: Option<Value> = match type_name.as_str() {
        "BOOL" => row.try_get::<bool, _>(i).ok().map(Value::Bool),
        "INT2" => row.try_get::<i16, _>(i).ok().map(|v| Value::from(v as i64)),
        "INT4" => row.try_get::<i32, _>(i).ok().map(|v| Value::from(v as i64)),
        "INT8" => row.try_get::<i64, _>(i).ok().map(Value::from),
        "OID" => row.try_get::<sqlx::postgres::types::Oid, _>(i).ok().map(|v| Value::from(v.0 as i64)),
        // Through its shortest text form: 0.1f32 reads as 0.1, not 0.10000000149.
        "FLOAT4" => row.try_get::<f32, _>(i).ok().map(|v| num(v.to_string().parse().unwrap_or(v as f64))),
        "FLOAT8" => row.try_get::<f64, _>(i).ok().map(num),
        "NUMERIC" => Some(
            row.try_get::<rust_decimal::Decimal, _>(i)
                .ok()
                .and_then(|d| d.to_f64())
                .map(num)
                .unwrap_or(Value::Null),
        ),
        "TEXT" | "VARCHAR" | "BPCHAR" | "NAME" | "UNKNOWN" => {
            row.try_get::<String, _>(i).ok().map(Value::String)
        }
        "JSON" | "JSONB" => row.try_get::<Value, _>(i).ok(),
        "UUID" => row.try_get::<uuid::Uuid, _>(i).ok().map(|v| Value::String(v.to_string())),
        "DATE" => row.try_get::<chrono::NaiveDate, _>(i).ok().map(|v| Value::String(v.to_string())),
        "TIME" => row.try_get::<chrono::NaiveTime, _>(i).ok().map(|v| Value::String(v.to_string())),
        "TIMESTAMP" => {
            row.try_get::<chrono::NaiveDateTime, _>(i).ok().map(|v| Value::String(iso_naive(&v)))
        }
        "TIMESTAMPTZ" => row
            .try_get::<chrono::DateTime<chrono::Utc>, _>(i)
            .ok()
            .map(|v| Value::String(format!("{}+00:00", iso_naive(&v.naive_utc())))),
        "BYTEA" => Some(Value::Null),
        "TEXT[]" | "VARCHAR[]" | "BPCHAR[]" | "NAME[]" => {
            row.try_get::<Vec<Option<String>>, _>(i).ok().map(|v| list(v, Value::String))
        }
        "INT2[]" => row.try_get::<Vec<Option<i16>>, _>(i).ok().map(|v| list(v, |x| Value::from(x as i64))),
        "INT4[]" => row.try_get::<Vec<Option<i32>>, _>(i).ok().map(|v| list(v, |x| Value::from(x as i64))),
        "INT8[]" => row.try_get::<Vec<Option<i64>>, _>(i).ok().map(|v| list(v, Value::from)),
        "FLOAT4[]" => row.try_get::<Vec<Option<f32>>, _>(i).ok().map(|v| list(v, |x| num(x as f64))),
        "FLOAT8[]" => row.try_get::<Vec<Option<f64>>, _>(i).ok().map(|v| list(v, num)),
        "BOOL[]" => row.try_get::<Vec<Option<bool>>, _>(i).ok().map(|v| list(v, Value::Bool)),
        "NUMERIC[]" => row
            .try_get::<Vec<Option<rust_decimal::Decimal>>, _>(i)
            .ok()
            .map(|v| list(v, |x| x.to_f64().map(num).unwrap_or(Value::Null))),
        _ => None,
    };
    if let Some(value) = value {
        return value;
    }
    // Enums, citext and other text-like types arrive as UTF-8; binary ones
    // (geometry without ST_As*) as hex, like psycopg2 shows them.
    match raw.as_bytes() {
        Ok(bytes) => match std::str::from_utf8(bytes) {
            Ok(text) if !text.contains('\0') => Value::String(text.to_string()),
            _ => Value::String(hex::encode_upper(bytes)),
        },
        Err(_) => Value::Null,
    }
}

/// A row as a JSON object keyed by column name.
pub fn row_to_json(row: &PgRow) -> JsonMap {
    let mut out = JsonMap::new();
    for (i, column) in row.columns().iter().enumerate() {
        out.insert(column.name().to_string(), cell_to_json(row, i));
    }
    out
}

// ── Pools ──────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PoolKey {
    db: DbConfig,
    guards: bool,
    timeout_ms: i64,
}

/// Connection pools to the GIS databases, one per distinct connection data.
#[derive(Default)]
pub struct GisPools {
    pools: Mutex<HashMap<PoolKey, PgPool>>,
}

fn gis_connect_options(db: &DbConfig, guards: bool, timeout_ms: i64) -> PgConnectOptions {
    let mut options = PgConnectOptions::new()
        .host(&db.host)
        .port(db.port)
        .database(&db.name)
        .username(&db.user)
        .password(&db.password)
        .application_name("geoagents-gis")
        .disable_statement_logging();
    if !db.sslmode.is_empty() {
        if let Ok(mode) = PgSslMode::from_str(&db.sslmode) {
            options = options.ssl_mode(mode);
        }
    }
    if guards {
        // Startup parameters: read-only session and statement_timeout. If the
        // database is behind a pooler that rejects them (PgBouncer without
        // ignore_startup_parameters), disable with AGENTS_GIS_SESSION_GUARDS=false.
        let mut session = vec![("default_transaction_read_only", "on".to_string())];
        if timeout_ms > 0 {
            session.push(("statement_timeout", timeout_ms.to_string()));
        }
        options = options.options(session);
    }
    options
}

impl GisPools {
    fn pool(&self, settings: &Settings, db: &DbConfig) -> PgPool {
        let key = PoolKey {
            db: db.clone(),
            guards: settings.gis_session_guards,
            timeout_ms: settings.gis_statement_timeout_ms,
        };
        let mut pools = self.pools.lock().expect("gis pools lock");
        if let Some(pool) = pools.get(&key) {
            return pool.clone();
        }
        let pool = PgPoolOptions::new()
            .max_connections(8)
            .min_connections(0)
            .acquire_timeout(Duration::from_secs(15))
            .idle_timeout(Duration::from_secs(120))
            .connect_lazy_with(gis_connect_options(db, key.guards, key.timeout_ms));
        pools.insert(key, pool.clone());
        pool
    }
}

/// Connection data of an agent connection entry (`gis_db_connections[i]`),
/// with the password decrypted.
pub fn db_config_from_conn(settings: &Settings, conn_cfg: &Value) -> DbConfig {
    let text = |key: &str| conn_cfg.get(key).and_then(Value::as_str).unwrap_or("").to_string();
    let port = conn_cfg.get("port").and_then(crate::util::as_i64).unwrap_or(5432);
    DbConfig {
        name: text("db_name"),
        user: text("user"),
        password: decrypt(settings, &text("password")),
        host: text("host"),
        port: u16::try_from(port).unwrap_or(5432),
        sslmode: text("sslmode"),
    }
}

// ── Connection ─────────────────────────────────────────────────────────────

enum Inner {
    Pooled(PoolConnection<Postgres>),
    Single(Box<PgConnection>),
}

/// A connection to a GIS database. Queries take SQL with `%s` placeholders
/// and return rows as JSON objects.
pub struct GisConn {
    inner: Option<Inner>,
    deadline: Option<Instant>,
    global_timeout_ms: i64,
    /// statement_timeout was changed for a step deadline: restore on release.
    dirty: bool,
    in_tx: bool,
}

impl GisConn {
    fn new(inner: Inner, deadline: Option<Instant>, global_timeout_ms: i64) -> GisConn {
        GisConn { inner: Some(inner), deadline, global_timeout_ms, dirty: false, in_tx: false }
    }

    fn conn(&mut self) -> &mut PgConnection {
        match self.inner.as_mut().expect("connection in use") {
            Inner::Pooled(conn) => &mut *conn,
            Inner::Single(conn) => &mut *conn,
        }
    }

    /// Bounds statement_timeout to the time the step has left.
    async fn apply_deadline(&mut self) -> Result<(), GisError> {
        let Some(deadline) = self.deadline else { return Ok(()) };
        let remaining = deadline.saturating_duration_since(Instant::now()).as_millis() as i64;
        if remaining <= 0 {
            return Err(GisError::new("step timeout exceeded before query"));
        }
        let mut timeout_ms = remaining;
        if self.global_timeout_ms > 0 {
            timeout_ms = timeout_ms.min(self.global_timeout_ms);
        }
        let scope = if self.in_tx { "SET LOCAL" } else { "SET" };
        let sql = format!("{scope} statement_timeout = {timeout_ms}");
        sqlx::query(&sql).persistent(false).execute(self.conn()).await?;
        self.dirty = !self.in_tx;
        Ok(())
    }

    async fn rows(&mut self, sql: &str, params: &[P]) -> Result<Vec<PgRow>, GisError> {
        let sql = interpolate(sql, params)?;
        self.apply_deadline().await?;
        Ok(sqlx::query(&sql).persistent(false).fetch_all(self.conn()).await?)
    }

    /// All the rows of a query.
    pub async fn fetch_all(&mut self, sql: &str, params: &[P]) -> Result<Vec<JsonMap>, GisError> {
        Ok(self.rows(sql, params).await?.iter().map(row_to_json).collect())
    }

    /// The first row, if any.
    pub async fn fetch_optional(&mut self, sql: &str, params: &[P]) -> Result<Option<JsonMap>, GisError> {
        Ok(self.rows(sql, params).await?.first().map(row_to_json))
    }

    /// The first row; an error if the query returns none.
    pub async fn fetch_one(&mut self, sql: &str, params: &[P]) -> Result<JsonMap, GisError> {
        self.fetch_optional(sql, params)
            .await?
            .ok_or_else(|| GisError::new("query returned no rows"))
    }

    /// First column of the first row (null if there are no rows).
    pub async fn fetch_value(&mut self, sql: &str, params: &[P]) -> Result<Value, GisError> {
        Ok(self.rows(sql, params).await?.first().map(|row| cell_to_json(row, 0)).unwrap_or(Value::Null))
    }

    /// First column of the first row as bytes (a `bytea`, e.g. a vector tile).
    pub async fn fetch_bytes(&mut self, sql: &str, params: &[P]) -> Result<Option<Vec<u8>>, GisError> {
        let rows = self.rows(sql, params).await?;
        Ok(match rows.first() {
            Some(row) => row.try_get::<Option<Vec<u8>>, _>(0).map_err(GisError::from)?,
            None => None,
        })
    }

    /// Runs a statement that returns no rows. Returns the affected rows.
    pub async fn execute(&mut self, sql: &str, params: &[P]) -> Result<u64, GisError> {
        let sql = interpolate(sql, params)?;
        self.apply_deadline().await?;
        Ok(sqlx::query(&sql).persistent(false).execute(self.conn()).await?.rows_affected())
    }

    async fn begin_read_only(&mut self) -> Result<(), GisError> {
        sqlx::query("BEGIN READ ONLY").persistent(false).execute(self.conn()).await?;
        self.in_tx = true;
        if self.global_timeout_ms > 0 {
            let sql = format!("SET LOCAL statement_timeout = {}", self.global_timeout_ms);
            sqlx::query(&sql).persistent(false).execute(self.conn()).await?;
        }
        Ok(())
    }

    /// Ends the read-only transaction opened by [`Ctx::gis_readonly`].
    pub async fn finish(mut self) -> Result<(), GisError> {
        if self.in_tx {
            sqlx::query("ROLLBACK").persistent(false).execute(self.conn()).await?;
            self.in_tx = false;
        }
        Ok(())
    }
}

impl Drop for GisConn {
    fn drop(&mut self) {
        let Some(inner) = self.inner.take() else { return };
        match inner {
            Inner::Pooled(conn) => {
                if self.in_tx {
                    // Never give a connection with an open transaction back.
                    drop(conn.detach());
                } else if self.dirty {
                    // The session keeps the short timeout of the step: restore
                    // it before the connection is reused.
                    match tokio::runtime::Handle::try_current() {
                        Ok(handle) => {
                            handle.spawn(async move {
                                let mut conn = conn;
                                if sqlx::query("RESET statement_timeout")
                                    .persistent(false)
                                    .execute(&mut *conn)
                                    .await
                                    .is_err()
                                {
                                    drop(conn.detach());
                                }
                            });
                        }
                        Err(_) => drop(conn.detach()),
                    }
                }
            }
            Inner::Single(_) => {}
        }
    }
}

/// Opens a single, unpooled connection with the data of an agent connection
/// entry (to probe or inspect a database before it belongs to an agent).
/// The session has the usual guards: read-only and statement timeout.
pub async fn connect_once(settings: &Settings, conn_cfg: &Value) -> Result<GisConn, GisError> {
    let db = db_config_from_conn(settings, conn_cfg);
    let options = gis_connect_options(&db, settings.gis_session_guards, settings.gis_statement_timeout_ms);
    let conn = tokio::time::timeout(Duration::from_secs(15), options.connect())
        .await
        .map_err(|_| GisError::new("connection timed out"))??;
    Ok(GisConn::new(Inner::Single(Box::new(conn)), None, settings.gis_statement_timeout_ms))
}

// ── Context-aware resolution ───────────────────────────────────────────────

/// Connection entry of the agent that corresponds to a layer (or the default).
fn agent_conn_cfg_for_layer<'a>(agent: &'a Agent, layer: Option<&Value>) -> Result<&'a Value, GisError> {
    let conns = agent.connections();
    if let Some(alias) = layer.and_then(|l| l.get("_db_alias")).and_then(Value::as_str).filter(|a| !a.is_empty()) {
        return conns
            .iter()
            .find(|c| c.get("alias").and_then(Value::as_str) == Some(alias))
            .ok_or_else(|| {
                GisError::new(format!(
                    "Layer '{}' points to connection '{alias}', which no longer exists in the agent. \
                     Inspect the catalog again.",
                    layer.and_then(|l| l.get("name")).and_then(Value::as_str).unwrap_or("")
                ))
            });
    }
    conns
        .iter()
        .find(|c| c.get("is_default").map(crate::util::truthy).unwrap_or(false))
        .or_else(|| conns.first())
        .ok_or_else(|| GisError::new("The agent has no GIS connections"))
}

fn conn_alias(conn_cfg: &Value) -> &str {
    conn_cfg.get("alias").and_then(Value::as_str).unwrap_or("default")
}

impl Ctx {
    fn agent_with_connections(&self) -> Option<&Agent> {
        self.agent.as_deref().filter(|agent| !agent.connections().is_empty())
    }

    /// Database where the given layers live. With several layers, all must be
    /// in the same connection: a SQL statement cannot cross databases, so it
    /// is rejected instead of querying the wrong one.
    fn resolve_gis_db(&self, layers: &[&Value]) -> Result<DbConfig, GisError> {
        let settings = self.settings();
        let Some(agent) = self.agent_with_connections() else {
            if settings.gis_db_alias == "gis_remote" {
                return settings
                    .gis_remote_db
                    .clone()
                    .ok_or_else(|| GisError::new("AGENTS_GIS_DB_ALIAS=gis_remote but GIS_REMOTE_DB_HOST is not set"));
            }
            return Ok(settings.db.clone());
        };
        if layers.is_empty() {
            return Ok(db_config_from_conn(settings, agent_conn_cfg_for_layer(agent, None)?));
        }
        let mut chosen: Option<&Value> = None;
        for layer in layers {
            let conn_cfg = agent_conn_cfg_for_layer(agent, Some(layer))?;
            match chosen {
                None => chosen = Some(conn_cfg),
                Some(current) if conn_alias(current) != conn_alias(conn_cfg) => {
                    let names: Vec<String> = layers
                        .iter()
                        .map(|l| {
                            format!(
                                "{}→{}",
                                l.get("name").and_then(Value::as_str).unwrap_or(""),
                                agent_conn_cfg_for_layer(agent, Some(l)).map(conn_alias).unwrap_or("?")
                            )
                        })
                        .collect();
                    return Err(GisError::new(format!(
                        "The layers are in different GIS connections ({}); this operation needs \
                         them in the same database.",
                        names.join(", ")
                    )));
                }
                Some(_) => {}
            }
        }
        Ok(db_config_from_conn(settings, chosen.expect("at least one layer")))
    }

    /// Connection for the GIS tools. Always pass the layers that take part in
    /// the query: without them the default connection is used, which is wrong
    /// for layers of another connection.
    pub async fn gis(&self, layers: &[&Value]) -> Result<GisConn, GisError> {
        let db = self.resolve_gis_db(layers)?;
        let pool = self.app.gis_pools.pool(self.settings(), &db);
        let conn = pool.acquire().await?;
        Ok(GisConn::new(Inner::Pooled(conn), self.deadline, self.settings().gis_statement_timeout_ms))
    }

    /// Like [`Ctx::gis`], inside a `READ ONLY` transaction with statement
    /// timeout, whatever the session guards are. Call `finish()` when done.
    pub async fn gis_readonly(&self, layers: &[&Value]) -> Result<GisConn, GisError> {
        let mut conn = self.gis(layers).await?;
        conn.begin_read_only().await?;
        Ok(conn)
    }

    /// Active layer catalog: the one of the agent in context, or the global one.
    pub fn gis_layers(&self) -> Vec<Value> {
        match &self.agent {
            Some(agent) => agent.layers().to_vec(),
            None => self.settings().gis_layers.clone(),
        }
    }

    /// Configuration of a layer by name.
    pub fn layer_cfg(&self, layer_name: &str) -> Option<Value> {
        let find = |layers: &[Value]| {
            layers.iter().find(|l| l.get("name").and_then(Value::as_str) == Some(layer_name)).cloned()
        };
        match &self.agent {
            Some(agent) => find(agent.layers()),
            None => find(&self.settings().gis_layers),
        }
    }

    /// PostgreSQL schema of the GIS layers; with a layer, the one of the
    /// connection that layer belongs to.
    pub fn gis_schema(&self, layer: Option<&Value>) -> String {
        if let Some(agent) = self.agent_with_connections() {
            return agent_conn_cfg_for_layer(agent, layer)
                .ok()
                .and_then(|c| c.get("schema").and_then(Value::as_str))
                .filter(|s| !s.is_empty())
                .unwrap_or("public")
                .to_string();
        }
        self.settings().gis_schema.clone()
    }

    /// `"schema"."table"`, or just `"table"` in the public schema.
    pub fn qualified_table(&self, layer: &Value) -> String {
        let schema = layer
            .get("schema")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| self.gis_schema(Some(layer)));
        let table = layer.get("table").and_then(Value::as_str).unwrap_or("");
        if !schema.is_empty() && schema != "public" {
            format!("{}.{}", quote_col(&schema), quote_col(table))
        } else {
            quote_col(table)
        }
    }
}

// ── SQL helpers ────────────────────────────────────────────────────────────

/// Wraps an identifier in double quotes.
pub fn quote_col(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

/// `layer.get(key, default)` for string settings of a layer.
pub fn layer_str<'a>(layer: &'a Value, key: &str, default: &'a str) -> &'a str {
    layer.get(key).and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or(default)
}

/// Geometry column of a layer (default `the_geom`).
pub fn layer_geom_col(layer: &Value) -> &str {
    layer_str(layer, "geom_col", "the_geom")
}

/// Id column of a layer (default `id`).
pub fn layer_id_col(layer: &Value) -> &str {
    layer_str(layer, "id_col", "id")
}

/// SRID of the layer (`srid` or `_srid`, default 4326).
pub fn get_layer_srid(layer: &Value) -> i64 {
    ["srid", "_srid"]
        .iter()
        .filter_map(|key| layer.get(*key).and_then(crate::util::as_i64))
        .find(|srid| *srid != 0)
        .unwrap_or(4326)
}

/// Wraps a geometry expression with ST_Transform to 4326 if needed.
pub fn geom_to_4326(expr: &str, srid: i64) -> String {
    if srid == 4326 {
        expr.to_string()
    } else {
        format!("ST_Transform({expr}, 4326)")
    }
}

/// SQL fragment for the envelope of a 4326 bbox in the SRID of the layer.
/// Takes 4 parameters: west, south, east, north.
pub fn bbox_in_layer_srid(srid: i64) -> String {
    if srid == 4326 {
        "ST_MakeEnvelope(%s, %s, %s, %s, 4326)".to_string()
    } else {
        format!("ST_Transform(ST_MakeEnvelope(%s, %s, %s, %s, 4326), {srid})")
    }
}

/// SQL fragment for a lon/lat 4326 point in the SRID of the layer.
/// Takes 2 parameters: lon, lat.
pub fn point_in_layer_srid(srid: i64) -> String {
    if srid == 4326 {
        "ST_SetSRID(ST_MakePoint(%s, %s), 4326)".to_string()
    } else {
        format!("ST_Transform(ST_SetSRID(ST_MakePoint(%s, %s), 4326), {srid})")
    }
}

/// Condition `geom && box` (indexable with GIST) that contains everything
/// within `radius_m` of the point. Returns `(sql, params)`, or `("", [])`
/// when bounding by box is not safe.
///
/// It is only a prefilter: the exact result still comes from ST_DWithin. The
/// box has a 10 % + 10 m margin for the distortion of the geodesic buffer and
/// of the reprojection. Near the poles or the antimeridian it is not applied.
pub fn radius_bbox_prefilter(qgeom: &str, srid: i64, lon: f64, lat: f64, radius_m: f64) -> (String, Vec<P>) {
    if !(radius_m > 0.0 && radius_m <= 100_000.0) || lat.abs() > 80.0 || lon.abs() > 178.0 {
        return (String::new(), vec![]);
    }
    let mut envelope = "ST_Envelope(ST_Buffer(ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography, %s)::geometry)"
        .to_string();
    if srid != 4326 {
        // Densified before reprojecting: the sides of the box bend.
        envelope = format!("ST_Envelope(ST_Transform(ST_Segmentize({envelope}, 0.01), {srid}))");
    }
    (format!("{qgeom} && {envelope}"), params![lon, lat, radius_m * 1.1 + 10.0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolates_literals() {
        let sql = interpolate(
            "SELECT * FROM t WHERE a = %s AND b = %s AND c LIKE '50%%' AND d = %s AND e = %s AND f = %s",
            &params!["O'Brien", 5, -2.5, true, Option::<i64>::None],
        )
        .unwrap();
        assert_eq!(
            sql,
            "SELECT * FROM t WHERE a = 'O''Brien' AND b = 5 AND c LIKE '50%' AND d =  -2.5 AND e = true AND f = NULL"
        );
    }

    #[test]
    fn escapes_backslashes_and_rejects_nul() {
        let sql = interpolate("SELECT %s", &params!["a\\' OR 1=1 --"]).unwrap();
        assert_eq!(sql, "SELECT  E'a\\\\'' OR 1=1 --'");
        assert!(interpolate("SELECT %s", &params!["a\0b"]).is_err());
    }

    #[test]
    fn placeholder_count_must_match() {
        assert!(interpolate("SELECT %s, %s", &params![1]).is_err());
        assert!(interpolate("SELECT %s", &params![1, 2]).is_err());
        assert_eq!(interpolate("SELECT 10 % 3", &[]).unwrap(), "SELECT 10 % 3");
    }

    #[test]
    fn renders_lists_and_floats() {
        let sql = interpolate("x = ANY(%s) AND y = ANY(%s) AND z > %s", &[
            P::from(vec!["a", "b"]),
            P::List(vec![]),
            P::Float(1e-7),
        ])
        .unwrap();
        assert_eq!(sql, "x = ANY(ARRAY['a','b']) AND y = ANY('{}') AND z > 1e-7");
    }

    #[test]
    fn sql_helpers() {
        assert_eq!(quote_col("na\"me"), "\"na\"\"me\"");
        assert_eq!(geom_to_4326("\"g\"", 25830), "ST_Transform(\"g\", 4326)");
        assert_eq!(get_layer_srid(&serde_json::json!({"_srid": 25830})), 25830);
        assert_eq!(get_layer_srid(&serde_json::json!({})), 4326);
        let (sql, params) = radius_bbox_prefilter("\"g\"", 4326, -6.0, 37.0, 100.0);
        assert!(sql.starts_with("\"g\" && ST_Envelope("));
        assert_eq!(params.len(), 3);
        assert_eq!(radius_bbox_prefilter("\"g\"", 4326, -6.0, 85.0, 100.0).0, "");
    }
}
