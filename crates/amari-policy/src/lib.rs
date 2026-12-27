//! Decides what the map keeps.
//!
//! One update runs `begin -> observe* -> plan -> decide -> commit`. Nothing in the store changes before
//! `commit`, so a caller that fails to apply a decision can `abort` and stay consistent.

pub mod config;
pub mod decisions;
pub mod feedback;
pub mod manager;
pub mod session;
pub mod views;

pub use config::{EvictionOrder, PolicyConfig};
pub use decisions::{Decision, Importance, Merge, Report};
pub use feedback::{Feedback, FeedbackConfig, Mode};
pub use manager::MemoryManager;
pub use views::{Certificate, ReferenceView, Share};
