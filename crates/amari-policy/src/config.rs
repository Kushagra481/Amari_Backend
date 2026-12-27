use amari_core::{Error, Result};
use amari_fim::PosePrior;
use amari_memory::HierarchyConfig;
use serde::{Deserialize, Serialize};

use crate::feedback::FeedbackConfig;

/// What decides which Gaussian is discarded first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EvictionOrder {
    /// Lowest opacity: conventional pruning.
    Opacity,
    /// Smallest share of rendered pixels: significance pruning.
    Visual,
    /// Smallest visual share while every view's pose certificate holds, then the smallest share of
    /// either pose information or pixels.
    Information,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct PolicyConfig {
    /// Largest number of Gaussians in MonoGS's optimised map.
    pub budget: usize,
    /// After exceeding the budget the map is reduced to this fraction of it. The gap is a hysteresis
    /// band: it is filled by new keyframes before the next reduction.
    pub low_watermark: f64,
    /// Host memory for archived parameters.
    pub archive_bytes: usize,
    pub hierarchy: HierarchyConfig,
    pub prior: PosePrior,
    pub eviction: EvictionOrder,
    /// Allowed growth of the pose standard deviation of a reference view through eviction.
    pub max_std_growth: f64,
    /// The same while tracking is weakly constrained.
    pub guarded_std_growth: f64,
    /// Judge the worst direction (true) or the average over directions (false).
    pub directional: bool,
    pub consolidation: bool,
    pub archive: bool,
    pub feedback: bool,
    pub refinement: bool,
    /// Share of the budget that refinement may add per update.
    pub refine_fraction: f64,
    /// Views whose information the certificates protect.
    pub max_reference_views: usize,
    /// Depth range of retrieval and archiving in metres.
    pub far: f64,
    /// Image border added when deciding what is out of view, as a fraction of the image size.
    /// Retrieval uses no border, so a region at the edge cannot alternate between the two.
    pub archive_margin: f64,
    pub feedback_config: FeedbackConfig,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            budget: 10_000,
            low_watermark: 0.9,
            archive_bytes: 16 << 20,
            hierarchy: HierarchyConfig::default(),
            prior: PosePrior::default(),
            eviction: EvictionOrder::Information,
            max_std_growth: 1.05,
            guarded_std_growth: 1.02,
            directional: true,
            consolidation: true,
            archive: true,
            feedback: true,
            refinement: true,
            refine_fraction: 0.02,
            max_reference_views: 32,
            far: 10.0,
            archive_margin: 0.25,
            feedback_config: FeedbackConfig::default(),
        }
    }
}

impl PolicyConfig {
    pub fn validate(&self) -> Result<()> {
        let check = |ok: bool, reason: &str| {
            if ok {
                Ok(())
            } else {
                Err(Error::Invalid { what: "policy configuration", reason: reason.into() })
            }
        };
        check(self.budget > 0, "budget must be positive")?;
        check(self.low_watermark > 0.0 && self.low_watermark <= 1.0, "low_watermark must be in (0, 1]")?;
        check(self.max_std_growth >= 1.0, "max_std_growth must be at least 1")?;
        check(
            (1.0..=self.max_std_growth).contains(&self.guarded_std_growth),
            "guarded_std_growth must be between 1 and max_std_growth",
        )?;
        check((0.0..=1.0).contains(&self.refine_fraction), "refine_fraction must be in [0, 1]")?;
        check(self.max_reference_views > 0, "max_reference_views must be positive")?;
        check(self.far > 0.0 && self.archive_margin >= 0.0, "far and archive_margin must not be negative")?;
        check(self.prior.translation > 0.0 && self.prior.rotation > 0.0, "prior must be positive")?;
        self.feedback_config.validate()
    }
}
