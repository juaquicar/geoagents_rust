//! Integration tests of the server: the router driven in-process against the
//! development database. Without a database they are skipped.

mod common;

mod api;
mod mcp;
mod web;

/// Tests that run the real engine of the other crates (tools, GIS).
mod engine;
