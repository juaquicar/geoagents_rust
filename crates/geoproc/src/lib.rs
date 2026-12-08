//! Geoprocessing tools over the GIS layers: measures, overlays, joins,
//! clustering and topology checks, all computed by PostGIS.
//!
//! `register_all` adds every tool of this crate to the registry.

use geoagents_common::Registry;

pub mod centroid;
pub mod clip;
pub mod cluster_dbscan;
pub mod convex_hull;
pub mod count_within;
pub mod difference;
pub mod dissolve;
pub mod grid_stats;
pub mod helpers;
pub mod measure;
pub mod nearest_neighbor;
pub mod overlay;
pub mod spatial_join;
pub mod topology_check;
pub mod voronoi;
pub mod within_distance;

pub fn register_all(registry: &mut Registry) {
    registry.register(centroid::SpatialCentroidTool);
    registry.register(clip::SpatialClipTool);
    registry.register(cluster_dbscan::SpatialClusterDbscanTool);
    registry.register(convex_hull::SpatialConvexHullTool);
    registry.register(count_within::SpatialCountWithinTool);
    registry.register(difference::SpatialDifferenceTool);
    registry.register(dissolve::SpatialDissolveTool);
    registry.register(grid_stats::SpatialGridStatsTool);
    registry.register(measure::SpatialMeasureTool);
    registry.register(nearest_neighbor::SpatialNearestNeighborTool);
    registry.register(overlay::SpatialOverlayTool);
    registry.register(spatial_join::SpatialJoinTool);
    registry.register(topology_check::SpatialTopologyCheckTool);
    registry.register(voronoi::SpatialVoronoiTool);
    registry.register(within_distance::SpatialWithinDistanceTool);
}
