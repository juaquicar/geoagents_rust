//! Heuristics over the goal: domain, analysis types, suggested tools and
//! strategies. Port of the Python package `agents_core.heuristics`; it lives
//! here because the planner needs it.

pub mod catalog;
pub mod classification;
pub mod planner;
pub mod replan;
pub mod selection;
pub mod strategy;
pub mod text;

pub use catalog::{tool_sequence_signature, KEYWORD_ANALYSIS_TYPES, TOOL_ANALYSIS_TYPES};
pub use classification::{add_unique, classify_goal_domain, infer_analysis_types, infer_layers};
pub use planner::build_planner_heuristics;
pub use replan::{select_fallback_tools, FALLBACK_MAP};
pub use selection::select_initial_tools;
pub use strategy::recommend_strategy;
pub use text::{build_goal_signature, goal_keywords, normalize_goal, strip_accents, STOPWORDS};
