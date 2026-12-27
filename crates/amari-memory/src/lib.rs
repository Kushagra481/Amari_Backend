//! One hierarchical store for the whole map: spatial index, level of detail and archive.
//!
//! Ownership: a Gaussian's parameters live in MonoGS while it is active and in Amari once it is not.
//! For active Gaussians the hierarchy keeps only identity and position.

pub mod consolidation;
pub mod hierarchy;

pub use consolidation::{merge, merge_cost, MAX_MERGE_COST};
pub use hierarchy::{Archived, Change, Hierarchy, HierarchyConfig, NodeKey, NodeSummary, State};
