//! GIS tools (spatial.*), database inspection and vector tiles.

pub mod inspect;
pub mod mvt;
pub mod network;
pub mod support;
pub mod tools_aggregate;
pub mod tools_buffer;
pub mod tools_context;
pub mod tools_intersects;
pub mod tools_nearby;
pub mod tools_network_trace;
pub mod tools_query;
pub mod tools_spatial;

use geoagents_common::Registry;

pub use tools_aggregate::SpatialAggregateTool;
pub use tools_buffer::SpatialBufferTool;
pub use tools_context::SpatialContextPackTool;
pub use tools_intersects::SpatialIntersectsTool;
pub use tools_nearby::SpatialNearbyTool;
pub use tools_network_trace::{
    clear_network_rows_cache, SpatialNetworkServiceAreaTool, SpatialNetworkTraceTool, SpatialRouteCostTool,
};
pub use tools_query::SpatialQueryLayerTool;
pub use tools_spatial::SpatialSummaryTool;

/// Names of the tools this crate registers.
pub const TOOL_NAMES: [&str; 10] = [
    "spatial.aggregate",
    "spatial.buffer",
    "spatial.context_pack",
    "spatial.intersects",
    "spatial.nearby",
    "spatial.network_service_area",
    "spatial.network_trace",
    "spatial.query_layer",
    "spatial.route_cost",
    "spatial.summary",
];

/// Adds every tool of this crate to the registry.
pub fn register_all(registry: &mut Registry) {
    registry.register(SpatialAggregateTool);
    registry.register(SpatialBufferTool);
    registry.register(SpatialContextPackTool);
    registry.register(SpatialIntersectsTool);
    registry.register(SpatialNearbyTool);
    registry.register(SpatialNetworkServiceAreaTool);
    registry.register(SpatialNetworkTraceTool);
    registry.register(SpatialQueryLayerTool);
    registry.register(SpatialRouteCostTool);
    registry.register(SpatialSummaryTool);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registers_every_tool_once() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        let names = registry.names();
        for name in TOOL_NAMES {
            assert!(names.iter().any(|n| n == name), "{name} is not registered");
        }
        // The two utils.* tools come with the registry.
        assert_eq!(names.len(), TOOL_NAMES.len() + 2);
        for tool in registry.list() {
            let schema = tool.input_schema();
            assert_eq!(schema["type"], "object", "{}", tool.name());
            assert!(schema["properties"].is_object() && schema["required"].is_array(), "{}", tool.name());
            assert!(!tool.description().is_empty());
        }
    }
}
