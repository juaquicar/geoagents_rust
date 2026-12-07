//! Shared foundation of GeoAgents: settings, database models, secrets,
//! execution context, tool contract and GIS database access.

pub mod access;
pub mod config;
pub mod ctx;
pub mod db;
pub mod gis;
pub mod inference;
pub mod introspection;
pub mod models;
pub mod secrets;
pub mod steps;
pub mod tools;
pub mod util;

pub use config::Settings;
pub use ctx::{App, Ctx, LlmConfig};
pub use gis::{GisConn, GisError, P};
pub use tools::{Registry, Tool, ToolResult};

/// JSON object, the shape of tool arguments, layer configs and results.
pub type JsonMap = serde_json::Map<String, serde_json::Value>;
