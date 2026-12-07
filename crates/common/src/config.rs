//! Settings, read from the environment (and `.env` / `.env.local`).
//!
//! Variable names are the ones of the Python GeoAgents, so an existing `.env`
//! keeps working. `GEOAGENTS_SECRET_KEY` / `GEOAGENTS_DEBUG` are accepted as
//! aliases of `DJANGO_SECRET_KEY` / `DJANGO_DEBUG`.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

const DEV_SECRET_KEY: &str = "geoagents-insecure-development-key";

fn env_str(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_string())
}

fn env_first(names: &[&str], default: &str) -> String {
    for name in names {
        if let Ok(value) = std::env::var(name) {
            if !value.is_empty() {
                return value;
            }
        }
    }
    default.to_string()
}

fn env_bool(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(value) => matches!(value.trim().to_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        Err(_) => default,
    }
}

fn env_list(name: &str) -> Vec<String> {
    env_str(name, "")
        .split(',')
        .map(|item| item.trim().to_string())
        .filter(|item| !item.is_empty())
        .collect()
}

fn env_num<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(default)
}

/// Connection data of a PostgreSQL database.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DbConfig {
    pub name: String,
    pub user: String,
    pub password: String,
    pub host: String,
    pub port: u16,
    pub sslmode: String,
}

#[derive(Debug, Clone)]
pub struct Settings {
    pub base_dir: PathBuf,
    pub debug: bool,
    pub secret_key: String,
    pub allowed_hosts: Vec<String>,
    pub behind_proxy: bool,

    /// GeoAgents own database.
    pub db: DbConfig,
    /// Optional global remote GIS database (`GIS_REMOTE_DB_*`).
    pub gis_remote_db: Option<DbConfig>,
    /// `default` or `gis_remote`: where the layers of `gis_layers` live when
    /// the agent has no connections of its own.
    pub gis_db_alias: String,
    pub gis_schema: String,
    /// Global layer catalog (fallback when the agent has none).
    pub gis_layers: Vec<Value>,
    pub gis_statement_timeout_ms: i64,
    pub gis_session_guards: bool,
    pub gis_network_cache_ttl_s: f64,
    pub gis_map_layer_max_features: i64,
    pub gis_mvt_min_zoom: i64,
    pub gis_mvt_max_zoom: i64,
    pub gis_mvt_tile_max_features: i64,
    pub gis_mvt_max_fields: i64,

    pub llm_provider: String,
    pub llm_api_key: String,
    pub llm_base_url: String,
    pub openai_api_key: String,
    pub anthropic_api_key: String,
    pub opencode_api_key: String,
    pub llm_effort: String,
    pub default_llm_model: String,
    pub llm_settings_from_db: bool,
    pub llm_structured_outputs: bool,
    pub llm_timeout_seconds: f64,
    pub llm_max_retries: u32,
    pub synthesizer_timeout_seconds: f64,
    pub synthesizer_max_items: i64,
    pub response_language: String,
    pub secrets_key: String,
    pub planner_evals_path: String,
    pub planner_evals_workers: usize,

    pub max_planner_tool_steps: usize,
    pub max_replans: usize,
    pub step_max_retries: i64,
    pub step_retry_backoff_s: f64,
    pub final_geojson_limit: i64,

    /// `thread` (tasks of the web process) or `worker` (database queue).
    pub run_executor: String,
    pub async_max_runs: usize,
    pub run_stale_after_s: i64,

    pub mcp_enabled: bool,
    pub public_base_url: String,
    pub mcp_tunnel: bool,
    pub mcp_tunnel_expose_all: bool,
    pub mcp_access_token_ttl_s: i64,
    pub mcp_refresh_token_ttl_s: i64,
    pub mcp_code_ttl_s: i64,
    pub mcp_max_result_chars: usize,

    /// Built viewer (`frontend/dist`).
    pub frontend_dist: PathBuf,
}

fn demo_layers() -> Vec<Value> {
    ["point", "polygon", "line"]
        .iter()
        .map(|kind| {
            json!({
                "name": format!("demo_{kind}s"),
                "table": format!("demo_{kind}s"),
                "geom_col": "the_geom",
                "id_col": "id",
                "fields": ["name"],
                "filter_fields": ["name"],
                "geometry_kind": kind,
            })
        })
        .collect()
}

fn load_layers_catalog(base_dir: &Path) -> Vec<Value> {
    let path = base_dir.join("gis_layers_catalog.json");
    if let Ok(text) = std::fs::read_to_string(&path) {
        match serde_json::from_str::<Vec<Value>>(&text) {
            Ok(layers) => return layers,
            Err(err) => tracing::warn!("{} is not a valid layer catalog: {err}", path.display()),
        }
    }
    demo_layers()
}

impl Settings {
    /// Loads `.env` and `.env.local` from `base_dir` (the current directory
    /// or `GEOAGENTS_BASE_DIR`) and reads the settings.
    pub fn from_env() -> anyhow::Result<Self> {
        let base_dir = std::env::var("GEOAGENTS_BASE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        // .env.local wins over .env; real environment variables win over both.
        let _ = dotenvy::from_path(base_dir.join(".env.local"));
        let _ = dotenvy::from_path(base_dir.join(".env"));
        Self::read(base_dir)
    }

    /// Reads the settings from the process environment, without loading files.
    pub fn read(base_dir: PathBuf) -> anyhow::Result<Self> {
        let debug = env_bool("GEOAGENTS_DEBUG", env_bool("DJANGO_DEBUG", false));
        let mut secret_key = env_first(&["GEOAGENTS_SECRET_KEY", "DJANGO_SECRET_KEY"], "");
        if secret_key.is_empty() {
            if !debug {
                anyhow::bail!(
                    "GEOAGENTS_SECRET_KEY is not set. Define it in .env, or use \
                     GEOAGENTS_DEBUG=true for local development."
                );
            }
            secret_key = DEV_SECRET_KEY.to_string();
        }

        let mcp_tunnel = env_bool("AGENTS_MCP_TUNNEL", false);
        let mut allowed_hosts = env_list("GEOAGENTS_ALLOWED_HOSTS");
        if allowed_hosts.is_empty() {
            allowed_hosts = env_list("DJANGO_ALLOWED_HOSTS");
        }
        if debug && allowed_hosts.is_empty() {
            allowed_hosts = vec!["localhost".into(), "127.0.0.1".into(), "[::1]".into()];
        }
        if mcp_tunnel {
            allowed_hosts.push(".trycloudflare.com".into());
        }

        let db = DbConfig {
            name: env_str("DB_NAME", "geoagents"),
            user: env_str("DB_USER", "geoagents"),
            password: env_str("DB_PASSWORD", "geoagents"),
            host: env_str("DB_HOST", "127.0.0.1"),
            port: env_num("DB_PORT", 5433),
            sslmode: env_str("DB_SSLMODE", ""),
        };
        let gis_remote_host = env_str("GIS_REMOTE_DB_HOST", "");
        let gis_remote_db = (!gis_remote_host.is_empty()).then(|| DbConfig {
            name: env_str("GIS_REMOTE_DB_NAME", ""),
            user: env_str("GIS_REMOTE_DB_USER", ""),
            password: env_str("GIS_REMOTE_DB_PASSWORD", ""),
            host: gis_remote_host.clone(),
            port: env_num("GIS_REMOTE_DB_PORT", 5432),
            sslmode: env_str("GIS_REMOTE_DB_SSLMODE", ""),
        });

        let frontend_dist = std::env::var("GEOAGENTS_FRONTEND_DIST")
            .map(PathBuf::from)
            .unwrap_or_else(|_| base_dir.join("frontend").join("dist"));

        Ok(Settings {
            debug,
            secret_key,
            allowed_hosts,
            behind_proxy: env_bool("GEOAGENTS_BEHIND_PROXY", env_bool("DJANGO_BEHIND_PROXY", false))
                || mcp_tunnel,
            db,
            gis_remote_db,
            gis_db_alias: env_str("AGENTS_GIS_DB_ALIAS", "default"),
            gis_schema: env_str("AGENTS_GIS_SCHEMA", "public"),
            gis_layers: load_layers_catalog(&base_dir),
            gis_statement_timeout_ms: env_num("AGENTS_GIS_STATEMENT_TIMEOUT_MS", 30000),
            gis_session_guards: env_bool("AGENTS_GIS_SESSION_GUARDS", true),
            gis_network_cache_ttl_s: env_num("AGENTS_GIS_NETWORK_CACHE_TTL_S", 30.0),
            gis_map_layer_max_features: env_num("GIS_MAP_LAYER_MAX_FEATURES", 1000),
            gis_mvt_min_zoom: env_num("GIS_MVT_MIN_ZOOM", 13),
            gis_mvt_max_zoom: env_num("GIS_MVT_MAX_ZOOM", 18),
            gis_mvt_tile_max_features: env_num("GIS_MVT_TILE_MAX_FEATURES", 5000),
            gis_mvt_max_fields: env_num("GIS_MVT_MAX_FIELDS", 12),

            llm_provider: env_str("AGENTS_LLM_PROVIDER", "openai"),
            llm_api_key: env_str("AGENTS_LLM_API_KEY", ""),
            llm_base_url: env_str("AGENTS_LLM_BASE_URL", ""),
            openai_api_key: env_str("OPENAI_API_KEY", ""),
            anthropic_api_key: env_str("ANTHROPIC_API_KEY", ""),
            opencode_api_key: env_str("OPENCODE_API_KEY", ""),
            llm_effort: env_str("AGENTS_LLM_EFFORT", ""),
            default_llm_model: env_str("AGENTS_DEFAULT_LLM_MODEL", ""),
            llm_settings_from_db: env_bool("AGENTS_LLM_SETTINGS_FROM_DB", true),
            llm_structured_outputs: env_bool("AGENTS_LLM_STRUCTURED_OUTPUTS", true),
            llm_timeout_seconds: env_num("AGENTS_OPENAI_TIMEOUT_SECONDS", 60.0),
            llm_max_retries: env_num("AGENTS_OPENAI_MAX_RETRIES", 2),
            synthesizer_timeout_seconds: env_num("AGENTS_SYNTHESIZER_TIMEOUT_SECONDS", 120.0),
            synthesizer_max_items: env_num("AGENTS_SYNTHESIZER_MAX_ITEMS", 25),
            response_language: env_str("AGENTS_RESPONSE_LANGUAGE", "auto"),
            secrets_key: env_str("AGENTS_SECRETS_KEY", ""),
            planner_evals_path: std::env::var("AGENTS_PLANNER_EVALS_PATH").unwrap_or_else(|_| {
                base_dir.join("evals").join("planner_cases.json").to_string_lossy().into_owned()
            }),
            planner_evals_workers: env_num("AGENTS_PLANNER_EVALS_WORKERS", 8),

            max_planner_tool_steps: env_num("AGENTS_MAX_PLANNER_TOOL_STEPS", 5),
            max_replans: env_num("AGENTS_MAX_REPLANS", 1),
            step_max_retries: env_num("AGENTS_STEP_MAX_RETRIES", 0),
            step_retry_backoff_s: env_num("AGENTS_STEP_RETRY_BACKOFF_S", 0.0),
            final_geojson_limit: env_num("AGENTS_FINAL_GEOJSON_LIMIT", 500),

            run_executor: env_str("AGENTS_RUN_EXECUTOR", "thread"),
            async_max_runs: env_num("AGENTS_ASYNC_MAX_RUNS", 4),
            run_stale_after_s: env_num("AGENTS_RUN_STALE_AFTER_S", 900),

            mcp_enabled: env_bool("AGENTS_MCP_ENABLED", true),
            public_base_url: env_str("AGENTS_PUBLIC_BASE_URL", "").trim().trim_end_matches('/').to_string(),
            mcp_tunnel,
            mcp_tunnel_expose_all: env_bool("AGENTS_MCP_TUNNEL_EXPOSE_ALL", false),
            mcp_access_token_ttl_s: env_num("AGENTS_MCP_ACCESS_TOKEN_TTL_S", 3600),
            mcp_refresh_token_ttl_s: env_num("AGENTS_MCP_REFRESH_TOKEN_TTL_S", 30 * 24 * 3600),
            mcp_code_ttl_s: env_num("AGENTS_MCP_CODE_TTL_S", 120),
            mcp_max_result_chars: env_num("AGENTS_MCP_MAX_RESULT_CHARS", 60000),

            frontend_dist,
            base_dir,
        })
    }

    pub fn uses_worker(&self) -> bool {
        self.run_executor.trim().eq_ignore_ascii_case("worker")
    }
}
