//! GeoAgents server: the REST API of the viewer, the MCP server with its
//! OAuth 2.1 authorization server, the viewer itself and the command line.
//!
//! The HTTP surface is built as a library so that it can be driven
//! in-process: [`build_app`] gives the state and [`router`] the routes.

pub mod api;
pub mod auth;
pub mod cli;
pub mod engine;
pub mod http;
pub mod mcp;
pub mod resp;
pub mod viewer;

use std::sync::Arc;

use axum::routing::any;
use axum::Router;
use geoagents_common::{db, App, Ctx, Registry, Settings};
use sqlx::PgPool;
use tower_http::trace::TraceLayer;

pub use engine::{DefaultEngine, Engine};

/// Routes of the server (axum patterns). The ones under `/api/` end with a
/// slash, as Django's.
pub const ROUTES: &[&str] = &[
    "/",
    "/static/{*path}",
    "/api/",
    "/api/token/",
    "/api/agents/",
    "/api/agents/{id}/",
    "/api/agents/{id}/inspect/",
    "/api/runs/",
    "/api/runs/{id}/",
    "/api/runs/{id}/execute/",
    "/api/runs/{id}/progress/",
    "/api/runs/{id}/steps/",
    "/api/runs/{id}/trace/",
    "/api/runs/{id}/geojson/",
    "/api/runs/{id}/feedback/",
    "/api/tools/",
    "/api/gis/connections/test/",
    "/api/gis/layers/",
    "/api/gis/features/",
    "/api/gis/mvt/bridge/",
    "/api/gis/tiles/{agent_id}/{layer}/{z}/{x}/{y}",
    "/api/llm/settings/",
    "/api/llm/models/",
    "/api/llm/test/",
    "/api/llm/evals/",
    "/mcp",
    "/mcp/",
    "/mcp/health",
    "/mcp/oauth/register",
    "/mcp/oauth/authorize",
    "/mcp/oauth/token",
    "/.well-known/oauth-protected-resource",
    "/.well-known/oauth-protected-resource/{*resource_path}",
    "/.well-known/oauth-authorization-server",
    "/.well-known/oauth-authorization-server/{*resource_path}",
];

/// State shared by the handlers.
#[derive(Clone)]
pub struct AppState {
    pub app: Arc<App>,
    /// Run execution and GIS inspection (replaceable in tests).
    pub engine: Arc<dyn Engine>,
    /// Rate limits of the OAuth endpoints.
    pub rate: Arc<mcp::oauth::RateLimiter>,
    /// PBKDF2 iterations of the passwords hashed from now on.
    pub password_iterations: u32,
    /// Routes that end with a slash, to redirect the same URL without it.
    slash_routes: Arc<matchit::Router<()>>,
}

impl AppState {
    pub fn new(app: Arc<App>) -> AppState {
        let mut slash_routes = matchit::Router::new();
        for route in ROUTES.iter().filter(|route| route.ends_with('/') && route.len() > 1) {
            slash_routes.insert(*route, ()).expect("valid route pattern");
        }
        AppState {
            app,
            engine: Arc::new(DefaultEngine),
            rate: Arc::new(mcp::oauth::RateLimiter::default()),
            password_iterations: auth::PBKDF2_ITERATIONS,
            slash_routes: Arc::new(slash_routes),
        }
    }

    pub fn with_engine(mut self, engine: Arc<dyn Engine>) -> AppState {
        self.engine = engine;
        self
    }

    /// The same state (database pool, engine, rate limits) with other settings.
    pub fn with_settings(&self, settings: Settings) -> AppState {
        let mut state = self.clone();
        state.app = App::new(settings, self.app.db.clone(), tool_registry());
        state
    }

    pub fn settings(&self) -> &Settings {
        &self.app.settings
    }

    pub fn db(&self) -> &PgPool {
        &self.app.db
    }

    /// Context of a request: no agent yet.
    pub fn ctx(&self) -> Ctx {
        Ctx::new(Arc::clone(&self.app))
    }

    pub(crate) fn has_route(&self, path: &str) -> bool {
        self.slash_routes.at(path).is_ok()
    }
}

/// Every tool of GeoAgents.
pub fn tool_registry() -> Registry {
    let mut registry = Registry::new();
    geoagents_gis::register_all(&mut registry);
    geoagents_geoproc::register_all(&mut registry);
    registry
}

/// Connects to the database and builds the state of the application.
pub async fn build_app(settings: Settings) -> anyhow::Result<AppState> {
    let pool = db::connect(&settings.db).await?;
    Ok(AppState::new(App::new(settings, pool, tool_registry())))
}

/// The whole HTTP surface.
pub fn router(state: AppState) -> Router {
    use api::{agents, gis, llm, runs, token, tools};
    use mcp::{oauth, server};

    Router::new()
        .route("/", any(viewer::index))
        .route("/static/{*path}", any(viewer::asset))
        .route("/api/", any(api::root))
        .route("/api/token/", any(token::obtain))
        .route("/api/agents/", any(agents::collection))
        .route("/api/agents/{id}/", any(agents::item))
        .route("/api/agents/{id}/inspect/", any(agents::inspect))
        .route("/api/runs/", any(runs::collection))
        .route("/api/runs/{id}/", any(runs::item))
        .route("/api/runs/{id}/execute/", any(runs::execute))
        .route("/api/runs/{id}/progress/", any(runs::progress))
        .route("/api/runs/{id}/steps/", any(runs::steps))
        .route("/api/runs/{id}/trace/", any(runs::trace))
        .route("/api/runs/{id}/geojson/", any(runs::geojson))
        .route("/api/runs/{id}/feedback/", any(runs::feedback))
        .route("/api/tools/", any(tools::list))
        .route("/api/gis/connections/test/", any(gis::connection_test))
        .route("/api/gis/layers/", any(gis::layers))
        .route("/api/gis/features/", any(gis::features))
        .route("/api/gis/mvt/bridge/", any(gis::mvt_bridge))
        .route("/api/gis/tiles/{agent_id}/{layer}/{z}/{x}/{y}", any(gis::tile))
        .route("/api/llm/settings/", any(llm::settings))
        .route("/api/llm/models/", any(llm::models))
        .route("/api/llm/test/", any(llm::test))
        .route("/api/llm/evals/", any(llm::evals))
        .route("/mcp", any(server::mcp_endpoint))
        .route("/mcp/", any(server::mcp_endpoint))
        .route("/mcp/health", any(server::health))
        .route("/mcp/oauth/register", any(oauth::register))
        .route("/mcp/oauth/authorize", any(oauth::authorize))
        .route("/mcp/oauth/token", any(oauth::token))
        .route("/.well-known/oauth-protected-resource", any(oauth::protected_resource_metadata))
        .route(
            "/.well-known/oauth-protected-resource/{*resource_path}",
            any(oauth::protected_resource_metadata_for),
        )
        .route("/.well-known/oauth-authorization-server", any(oauth::authorization_server_metadata))
        .route(
            "/.well-known/oauth-authorization-server/{*resource_path}",
            any(oauth::authorization_server_metadata),
        )
        .fallback(http::fallback)
        .layer(axum::middleware::from_fn_with_state(state.clone(), http::guard))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}
