use amari_core::{Gaussian, GaussianId, ViewId};
use amari_fim::Observability;
use serde::{Deserialize, Serialize};

use crate::feedback::Mode;

/// Why a Gaussian matters. "Important" means more than an equal share of its view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Importance {
    Both,
    Localization,
    Visual,
    Redundant,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Merge {
    pub parent: Gaussian,
    pub children: Vec<GaussianId>,
}

/// Changes for MonoGS to apply to the map version named here, and to no other.
///
/// The lists are disjoint. Everything not listed is retained.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Decision {
    pub version: u64,
    /// Discard for good.
    pub evict: Vec<GaussianId>,
    /// Remove from the optimised map; Amari has taken over the parameters.
    pub archive: Vec<GaussianId>,
    /// Remove the children, insert the parent.
    pub consolidate: Vec<Merge>,
    /// Historical Gaussians to insert again under their old identity.
    pub retrieve: Vec<Gaussian>,
    /// Stand-ins to remove in favour of their originals.
    pub split: Vec<(GaussianId, Vec<Gaussian>)>,
    /// Active Gaussians that MonoGS should densify.
    pub refine: Vec<GaussianId>,
    pub report: Report,
}

impl Decision {
    /// Identities that leave the optimised map.
    pub fn removed(&self) -> impl Iterator<Item = GaussianId> + '_ {
        self.evict
            .iter()
            .chain(&self.archive)
            .chain(self.consolidate.iter().flat_map(|m| &m.children))
            .chain(self.split.iter().map(|(id, _)| id))
            .copied()
    }

    /// Gaussians that enter it.
    pub fn inserted(&self) -> impl Iterator<Item = &Gaussian> + '_ {
        self.consolidate.iter().map(|m| &m.parent).chain(&self.retrieve).chain(self.split.iter().flat_map(|(_, g)| g))
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub update: u64,
    pub mode: Mode,
    pub active_before: usize,
    pub active_after: usize,
    pub archived: usize,
    pub archive_bytes: usize,
    pub discarded: u64,
    /// Evictions made after no Gaussian was left that every certificate allowed. Non-zero means the
    /// budget is too small for the requested pose guarantee.
    pub uncertified: usize,
    /// Smallest guaranteed information fraction over all reference views, and the view it belongs to.
    pub guaranteed: f64,
    pub weakest_view: Option<ViewId>,
    pub observability: Option<Observability>,
    /// Counts of both / localization / visual / redundant Gaussians.
    pub importance: [usize; 4],
}
