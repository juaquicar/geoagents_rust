//! Command line of GeoAgents: the server and the management commands
//! (what `manage.py` and `scripts/` did in the Python project).

pub mod demo;
pub mod tunnel;

use std::collections::HashSet;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail, Context};
use clap::{Args, Parser, Subcommand};
use geoagents_common::models::User;
use geoagents_common::{db, Settings};
use geoagents_core::background;
use geoagents_llm::{client as llm_client, evals};
use serde_json::{json, Value};
use tokio::sync::watch;

use crate::{auth, build_app, router, AppState};

#[derive(Parser)]
#[command(name = "geoagents", version, about = "GeoAgents: GIS agents over PostGIS (API, MCP server and viewer)")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
    /// Run the HTTP server (API, MCP and viewer)
    Serve(ServeArgs),
    /// Apply the pending database migrations
    Migrate,
    /// Create a user
    Createuser(CreateUserArgs),
    /// Change the password of a user
    Changepassword(ChangePasswordArgs),
    /// Print the API token of a user (created if missing)
    Token(TokenArgs),
    /// Execute the queued runs (AGENTS_RUN_EXECUTOR=worker)
    RunWorker(WorkerArgs),
    /// Publish the MCP server through a Cloudflare tunnel
    McpTunnel(tunnel::TunnelArgs),
    /// Evaluate the planner with a suite of cases (calls the real LLM)
    EvalPlanner(EvalArgs),
    /// Inspect a PostGIS database and print its layer catalog
    InspectGis(InspectArgs),
    /// Create the demo tables, a few features and the demo agent
    BootstrapDb(BootstrapArgs),
    /// Replace the demo data with a fictional fibre network
    SeedDemoNetwork,
}

#[derive(Args)]
pub struct ServeArgs {
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    #[arg(long, default_value_t = 8000)]
    pub port: u16,
    /// Do not apply the pending migrations on start
    #[arg(long)]
    pub no_migrate: bool,
}

#[derive(Args)]
pub struct CreateUserArgs {
    #[arg(long)]
    pub username: String,
    /// Password; asked on the terminal if missing
    #[arg(long, env = "GEOAGENTS_PASSWORD", hide_env_values = true)]
    pub password: Option<String>,
    #[arg(long, default_value = "")]
    pub email: String,
    /// Agent administrator
    #[arg(long)]
    pub staff: bool,
    #[arg(long)]
    pub superuser: bool,
}

#[derive(Args)]
pub struct ChangePasswordArgs {
    pub username: String,
    /// New password; asked on the terminal if missing
    #[arg(long, env = "GEOAGENTS_PASSWORD", hide_env_values = true)]
    pub password: Option<String>,
}

#[derive(Args)]
pub struct TokenArgs {
    pub username: String,
    /// Replace the token with a new one (the old one stops working)
    #[arg(long)]
    pub regenerate: bool,
}

#[derive(Args)]
pub struct WorkerArgs {
    /// Simultaneous runs (default: AGENTS_ASYNC_MAX_RUNS)
    #[arg(long, default_value_t = 0)]
    pub concurrency: usize,
    /// Seconds between queries while the queue is empty
    #[arg(long, default_value_t = 1.0)]
    pub poll_interval: f64,
    /// Process what is in the queue and exit
    #[arg(long)]
    pub once: bool,
}

#[derive(Args)]
pub struct EvalArgs {
    #[arg(long, default_value = "evals/planner_cases.json")]
    pub cases: String,
    /// Model to evaluate (default: the configured one)
    #[arg(long, default_value = "")]
    pub model: String,
    /// Case id; can be repeated
    #[arg(long)]
    pub only: Vec<String>,
    /// Times each case is planned
    #[arg(long, default_value_t = 1)]
    pub repeat: usize,
    /// Cases planned at the same time
    #[arg(long, default_value_t = 1)]
    pub workers: usize,
    /// Save the full report in this file
    #[arg(long = "json", default_value = "")]
    pub json_out: String,
    /// Fail if the pass rate is below this (0-1)
    #[arg(long, default_value_t = 0.0)]
    pub min_pass_rate: f64,
}

#[derive(Args)]
pub struct InspectArgs {
    /// Database to inspect: gis_remote (GIS_DB_*) or default
    #[arg(long, default_value = "gis_remote")]
    pub db_alias: String,
    /// Schema to inspect (default: AGENTS_GIS_SCHEMA)
    #[arg(long)]
    pub schema: Option<String>,
    /// Save the result in <base dir>/gis_layers_catalog.json
    #[arg(long)]
    pub save: bool,
    /// Only these tables
    #[arg(long, num_args = 0.., value_name = "TABLE")]
    pub include: Vec<String>,
    /// Leave these tables out
    #[arg(long, num_args = 0.., value_name = "TABLE")]
    pub exclude: Vec<String>,
}

#[derive(Args)]
pub struct BootstrapArgs {
    /// Empty the demo tables first
    #[arg(long)]
    pub reset: bool,
}

/// Runs a command to the end.
pub async fn run(cli: Cli) -> anyhow::Result<()> {
    let settings = Settings::from_env()?;
    match cli.command {
        Command::Serve(args) => serve(settings, args).await,
        Command::Migrate => {
            let state = build_app(settings).await?;
            db::migrate(state.db()).await?;
            println!("Migrations applied.");
            Ok(())
        }
        Command::Createuser(args) => create_user(&build_app(settings).await?, args).await,
        Command::Changepassword(args) => change_password(&build_app(settings).await?, args).await,
        Command::Token(args) => token(&build_app(settings).await?, args).await,
        Command::RunWorker(args) => run_worker(&build_app(settings).await?, args).await,
        Command::McpTunnel(args) => tunnel::run(&settings, args).await,
        Command::EvalPlanner(args) => eval_planner(&build_app(settings).await?, args).await,
        Command::InspectGis(args) => inspect_gis(&settings, args).await,
        Command::BootstrapDb(args) => demo::bootstrap(&build_app(settings).await?, args.reset).await,
        Command::SeedDemoNetwork => demo::seed_network(&build_app(settings).await?).await,
    }
}

/// Resolves when the process is asked to stop (Ctrl-C or SIGTERM).
pub async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

async fn serve(settings: Settings, args: ServeArgs) -> anyhow::Result<()> {
    let state = build_app(settings).await?;
    if !args.no_migrate {
        db::migrate(state.db()).await?;
    }
    let address = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&address).await.with_context(|| format!("cannot listen on {address}"))?;
    tracing::info!("GeoAgents listening on http://{}", listener.local_addr()?);
    // Without TCP_NODELAY a response that leaves in two segments waits for the
    // client's delayed ACK (~40 ms) before the second one is sent.
    let listener = axum::serve::ListenerExt::tap_io(listener, |tcp| {
        let _ = tcp.set_nodelay(true);
    });
    axum::serve(listener, router(state).into_make_service_with_connect_info::<SocketAddr>())
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    tracing::info!("GeoAgents stopped.");
    Ok(())
}

// ── Users ──────────────────────────────────────────────────────────────────

/// The password of the arguments, or asked twice on the terminal.
fn read_password(given: Option<String>) -> anyhow::Result<String> {
    let password = match given {
        Some(password) => password,
        None => {
            let password = rpassword::prompt_password("Password: ")?;
            if rpassword::prompt_password("Password (again): ")? != password {
                bail!("The passwords do not match.");
            }
            password
        }
    };
    if password.is_empty() {
        bail!("The password cannot be empty.");
    }
    Ok(password)
}

async fn user_by_name(state: &AppState, username: &str) -> anyhow::Result<User> {
    sqlx::query_as("SELECT * FROM users WHERE username = $1")
        .bind(username)
        .fetch_optional(state.db())
        .await?
        .ok_or_else(|| anyhow!("User not found: {username}"))
}

async fn create_user(state: &AppState, args: CreateUserArgs) -> anyhow::Result<()> {
    let password = read_password(args.password)?;
    let user = auth::create_user(
        state.db(),
        auth::NewUser {
            username: &args.username,
            password: Some(&password),
            email: &args.email,
            is_staff: args.staff || args.superuser,
            is_superuser: args.superuser,
        },
        state.password_iterations,
    )
    .await?;
    println!("User created: {} (id={})", user.username, user.id);
    Ok(())
}

async fn change_password(state: &AppState, args: ChangePasswordArgs) -> anyhow::Result<()> {
    let user = user_by_name(state, &args.username).await?;
    let password = read_password(args.password)?;
    auth::set_password(state.db(), user.id, &password, state.password_iterations).await?;
    println!("Password changed for {}.", user.username);
    Ok(())
}

async fn token(state: &AppState, args: TokenArgs) -> anyhow::Result<()> {
    let user = user_by_name(state, &args.username).await?;
    let key = if args.regenerate {
        auth::regenerate_token(state.db(), user.id).await?
    } else {
        auth::get_or_create_token(state.db(), user.id).await?
    };
    println!("{key}");
    Ok(())
}

// ── Worker ─────────────────────────────────────────────────────────────────

/// Picks up the runs queued with `AGENTS_RUN_EXECUTOR=worker` and executes
/// them. Several processes can run at once: the queue is in the database and
/// each run is claimed by a single worker.
async fn run_worker(state: &AppState, args: WorkerArgs) -> anyhow::Result<()> {
    let concurrency = if args.concurrency > 0 { args.concurrency } else { state.settings().async_max_runs }.max(1);
    let poll = Duration::from_secs_f64(args.poll_interval.max(0.05));
    let (stop_tx, stop_rx) = watch::channel(false);
    if !args.once {
        // On SIGTERM or Ctrl-C no more work is taken and the runs in
        // progress are waited for.
        tokio::spawn(async move {
            shutdown_signal().await;
            let _ = stop_tx.send(true);
        });
        println!("Worker running ({concurrency} simultaneous runs).");
    }

    let mut workers = Vec::new();
    for _ in 0..concurrency {
        let app = Arc::clone(&state.app);
        let mut stop = stop_rx.clone();
        let once = args.once;
        workers.push(tokio::spawn(async move {
            while !*stop.borrow() {
                match background::claim_next_queued_run(&app).await {
                    Ok(Some(run)) => {
                        println!("run {}: start", run.id);
                        background::run_claimed(&app, run.id).await;
                        println!("run {}: done", run.id);
                        continue;
                    }
                    Ok(None) if once => return,
                    Ok(None) => {}
                    Err(err) => tracing::error!("worker: could not read the queue: {err:#}"),
                }
                tokio::select! {
                    _ = tokio::time::sleep(poll) => {}
                    _ = stop.changed() => {}
                }
            }
        }));
    }
    for worker in workers {
        let _ = worker.await;
    }
    println!("Worker stopped.");
    Ok(())
}

// ── Planner evals ──────────────────────────────────────────────────────────

async fn eval_planner(state: &AppState, args: EvalArgs) -> anyhow::Result<()> {
    let suite = evals::load_suite(&args.cases).map_err(|err| anyhow!("Could not read {}: {err}", args.cases))?;
    let ctx = state.ctx();
    let configured = async {
        llm_client::ensure_configured(&ctx).await?;
        if args.model.is_empty() {
            llm_client::default_model(&ctx).await
        } else {
            Ok(args.model.clone())
        }
    };
    let model = configured.await.map_err(|err| anyhow!("The evaluation calls the real LLM: {err}"))?;
    let provider = llm_client::llm_config(&ctx).await?.provider;
    println!("Provider: {provider} · model: {model} · cases: {}", args.cases);

    let show = |result: &Value| {
        let passed = result.get("passed").and_then(Value::as_bool).unwrap_or(false);
        let tools: Vec<&str> = result
            .get("tools")
            .and_then(Value::as_array)
            .map(|tools| tools.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        println!(
            "{} {:<34} {:>6} ms  {}",
            if passed { "PASS" } else { "FAIL" },
            result.get("id").and_then(Value::as_str).unwrap_or(""),
            result.get("latency_ms").and_then(Value::as_i64).unwrap_or(0),
            if tools.is_empty() { "-".to_string() } else { tools.join(" -> ") },
        );
        for failure in result.get("failures").and_then(Value::as_array).into_iter().flatten() {
            println!("        {}", failure.as_str().unwrap_or(""));
        }
    };
    let ctx = llm_client::with_model(&ctx, &model).await?;
    let options = evals::SuiteOptions {
        only: (!args.only.is_empty()).then_some(args.only.as_slice()),
        repeat: args.repeat.max(1),
        workers: args.workers.max(1),
        on_result: Some(&show),
    };
    let mut report = evals::run_suite(&ctx, &suite, options).await?;
    report["model"] = json!(model);

    let summary = &report["summary"];
    let int = |key: &str| summary.get(key).and_then(Value::as_i64).unwrap_or(0);
    if int("cases") == 0 {
        bail!("No case matches --only.");
    }
    let pass_rate = summary.get("pass_rate").and_then(Value::as_f64).unwrap_or(0.0);
    println!(
        "\n{}/{} cases pass ({:.0}%) · latency: average {} ms, maximum {} ms · tokens: {} in ({} cached), {} out",
        int("passed"),
        int("cases"),
        pass_rate * 100.0,
        int("latency_ms_avg"),
        int("latency_ms_max"),
        int("prompt_tokens"),
        int("cached_tokens"),
        int("completion_tokens"),
    );
    if !args.json_out.is_empty() {
        std::fs::write(&args.json_out, serde_json::to_string_pretty(&report)?)?;
        println!("Report: {}", args.json_out);
    }
    if pass_rate < args.min_pass_rate {
        bail!("Pass rate {:.0}% below the minimum {:.0}%.", pass_rate * 100.0, args.min_pass_rate * 100.0);
    }
    Ok(())
}

// ── GIS inspection ─────────────────────────────────────────────────────────

const SKIP_TYPES: [&str; 7] = ["geometry", "geography", "bytea", "oid", "xid", "cid", "tid"];
const SYSTEM_COLS: [&str; 6] = ["tableoid", "cmax", "xmax", "cmin", "xmin", "ctid"];

/// Reads the tables with a PostGIS geometry column of the configured GIS
/// database and prints the layer catalog (`AGENTS_GIS_LAYERS`).
async fn inspect_gis(settings: &Settings, args: InspectArgs) -> anyhow::Result<()> {
    let schema = args.schema.clone().unwrap_or_else(|| settings.gis_schema.clone());
    let include: HashSet<&str> = args.include.iter().map(String::as_str).collect();
    let exclude: HashSet<&str> = args.exclude.iter().map(String::as_str).collect();

    let (alias, config) = match (&settings.gis_remote_db, args.db_alias.as_str()) {
        (Some(remote), "gis_remote") => ("gis_remote", remote),
        (_, "default") => ("default", &settings.db),
        (_, other) => {
            eprintln!("Database '{other}' is not configured. Using 'default'.");
            ("default", &settings.db)
        }
    };
    println!("Inspecting database '{alias}' · schema '{schema}' ...");
    let pool = db::connect(config).await.map_err(|err| anyhow!("Could not connect to the database '{alias}': {err}"))?;

    let tables: Vec<(String, String, Option<String>, Option<i32>)> = sqlx::query_as(
        "SELECT f_table_name::text, f_geometry_column::text, type::text, srid FROM geometry_columns \
         WHERE f_table_schema = $1 ORDER BY f_table_name",
    )
    .bind(&schema)
    .fetch_all(&pool)
    .await
    .map_err(|err| anyhow!("Could not inspect the database '{alias}': {err}"))?;
    if tables.is_empty() {
        eprintln!("No tables with geometry found in the schema '{schema}'.");
        return Ok(());
    }

    let mut catalog = Vec::new();
    for (table, geom_col, geom_type, srid) in tables {
        if (!include.is_empty() && !include.contains(table.as_str())) || exclude.contains(table.as_str()) {
            continue;
        }
        let columns: Vec<(String, String)> = sqlx::query_as(
            "SELECT column_name::text, data_type::text FROM information_schema.columns \
             WHERE table_schema = $1 AND table_name = $2 ORDER BY ordinal_position",
        )
        .bind(&schema)
        .bind(&table)
        .fetch_all(&pool)
        .await?;
        let columns: Vec<Value> = columns
            .into_iter()
            .filter(|(name, data_type)| {
                !SYSTEM_COLS.contains(&name.as_str())
                    && !SKIP_TYPES.contains(&data_type.to_lowercase().as_str())
                    && *name != geom_col
            })
            .map(|(name, data_type)| json!({"name": name, "data_type": data_type}))
            .collect();
        let geom_type = geom_type.filter(|kind| !kind.is_empty()).unwrap_or_else(|| "GEOMETRY".to_string());
        let kind = geoagents_gis::inspect::infer_geometry_kind(&geom_type);
        let id_col = geoagents_gis::inspect::infer_id_col(&columns);
        let fields: Vec<&str> =
            columns.iter().filter_map(|col| col["name"].as_str()).filter(|name| *name != id_col).collect();
        let mut entry = json!({
            "name": table,
            "table": table,
            "geom_col": geom_col,
            "id_col": id_col,
            "fields": fields,
            "filter_fields": fields,
            "geometry_kind": kind,
            "srid": srid.filter(|srid| *srid != 0).unwrap_or(4326),
            "geom_type": geom_type,
        });
        if schema != "public" {
            entry["schema"] = json!(schema);
        }
        println!("  ok {table:<40} {geom_type:<20} -> {kind}");
        catalog.push(entry);
    }
    println!("\nTotal: {} layer(s) found.", catalog.len());

    let catalog_json = serde_json::to_string_pretty(&catalog)?;
    println!("\n--- AGENTS_GIS_LAYERS ---");
    println!("{catalog_json}");
    if args.save {
        let path: PathBuf = settings.base_dir.join("gis_layers_catalog.json");
        std::fs::write(&path, &catalog_json)?;
        println!("\nCatalog saved in: {}", path.display());
        println!("Restart the server so that the settings load the new catalog.");
    }
    Ok(())
}
