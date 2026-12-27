//! Reference views: what each view's pose estimate depends on.

use std::collections::HashMap;

use amari_core::{error::check_len, unpack, Camera, Error, GaussianId, Info8, Result, ViewId, ViewInformation, PACKED};
use amari_fim::information::{marginal_basis, marginal_pose};
use amari_fim::observability::normalize;
use amari_fim::{Info6, Observability, PosePrior, Whitener};
use nalgebra::SMatrix;

/// What one Gaussian contributes to one view. All shares are fractions of that view's total.
#[derive(Debug, Clone, Copy)]
pub struct Share {
    information: [f32; PACKED],
    /// Share of rendered pixels.
    pub visual: f32,
    /// Largest share of pose information in any direction.
    pub worst: f32,
    /// Share of pose information averaged over directions.
    pub mean: f32,
    /// Mean absolute photometric residual over the pixels it covers.
    pub error: f32,
}

/// Limit on how much a view's pose estimate may degrade.
#[derive(Debug, Clone, Copy)]
pub struct Certificate {
    pub std_growth: f64,
    pub directional: bool,
}

/// A view as it was when last measured, together with everything evicted since.
#[derive(Debug, Clone)]
pub struct ReferenceView {
    pub camera: Camera,
    pub median_depth: f64,
    pub observability: Observability,
    pub residual: f64,
    pub measured: u64,
    total: Info8,
    removed: Info8,
    whitener: Whitener,
    shares: HashMap<GaussianId, Share>,
}

impl ReferenceView {
    pub fn new(info: &ViewInformation, prior: &PosePrior, update: u64) -> Result<Self> {
        let n = info.ids.len();
        check_len("total", PACKED, info.total.len())?;
        check_len("attribution", n * PACKED, info.attribution.len())?;
        check_len("visual", n, info.visual.len())?;
        check_len("error", n, info.error.len())?;
        let invalid = |reason: &str| Error::Invalid { what: "view information", reason: reason.into() };
        if !(info.median_depth.is_finite() && info.median_depth > 0.0 && info.pixels > 0.0) {
            return Err(invalid("median depth and pixel count must be positive"));
        }
        if !info.total.iter().chain(&info.attribution).all(|v| v.is_finite()) {
            return Err(invalid("information must be finite"));
        }
        let total = unpack(&info.total);
        let pose = marginal_pose(&total).ok_or_else(|| invalid("exposure information is indefinite"))?;
        let pose = normalize(&pose, info.median_depth);
        let whitener = Whitener::new(&pose, prior).ok_or_else(|| invalid("pose information is indefinite"))?;
        let basis = marginal_basis(&total).ok_or_else(|| invalid("exposure information is indefinite"))?;
        let mut shares = HashMap::with_capacity(n);
        for (i, &id) in info.ids.iter().enumerate() {
            let packed = &info.attribution[i * PACKED..(i + 1) * PACKED];
            let mass = info.visual[i].max(0.0);
            if mass == 0.0 {
                continue;
            }
            let part = Self::project(&basis, &unpack(packed), info.median_depth);
            let mut information = [0.0; PACKED];
            information.copy_from_slice(packed);
            shares.insert(
                id,
                Share {
                    information,
                    visual: mass / info.pixels as f32,
                    worst: whitener.max_share(&part) as f32,
                    mean: whitener.mean_share(&part) as f32,
                    error: info.error[i] / mass,
                },
            );
        }
        Ok(Self {
            camera: info.camera,
            median_depth: info.median_depth,
            observability: Observability::new(&pose, prior),
            residual: info.residual,
            measured: update,
            total,
            removed: Info8::zeros(),
            whitener,
            shares,
        })
    }

    fn project(basis: &SMatrix<f64, 8, 6>, part: &Info8, depth: f64) -> Info6 {
        normalize(&(basis.transpose() * part * basis), depth)
    }

    pub fn share(&self, id: GaussianId) -> Option<&Share> {
        self.shares.get(&id)
    }

    pub fn shares(&self) -> impl Iterator<Item = (GaussianId, &Share)> {
        self.shares.iter().map(|(&id, s)| (id, s))
    }

    /// Guaranteed fraction of pose information after also removing `extra`.
    ///
    /// Uses `F - 2 A(S)`, which bounds the information of any removed set from below however much its
    /// members overlap. In the directional form the result covers the worst direction, otherwise the
    /// geometric mean over directions.
    pub fn guaranteed(&self, extra: &Info8, directional: bool) -> f64 {
        let Some(pose) = marginal_pose(&(self.total - (self.removed + extra) * 2.0)) else {
            return 0.0;
        };
        let pose = normalize(&pose, self.median_depth);
        if directional {
            self.whitener.min_retained(&pose)
        } else {
            (-self.whitener.log_det_loss(&pose) / 6.0).exp()
        }
    }

    pub fn allows(&self, id: GaussianId, certificate: &Certificate) -> bool {
        match self.shares.get(&id) {
            Some(share) => {
                self.guaranteed(&unpack(&share.information), certificate.directional) >= certificate.std_growth.powi(-2)
            }
            None => true,
        }
    }

    /// Charges an eviction to this view.
    pub fn evict(&mut self, id: GaussianId) {
        if let Some(share) = self.shares.remove(&id) {
            self.removed += unpack(&share.information);
        }
    }

    /// Gives a stand-in the combined share of the Gaussians it replaces.
    pub fn merge(&mut self, parent: GaussianId, children: &[GaussianId]) {
        let mut combined: Option<Share> = None;
        for child in children {
            let Some(s) = self.shares.remove(child) else { continue };
            combined = Some(match combined {
                None => s,
                Some(mut c) => {
                    c.information.iter_mut().zip(&s.information).for_each(|(a, b)| *a += b);
                    c.error = (c.error * c.visual + s.error * s.visual) / (c.visual + s.visual);
                    c.visual += s.visual;
                    // An upper bound: the largest eigenvalue of a sum is at most the sum of the largest.
                    c.worst += s.worst;
                    c.mean += s.mean;
                    c
                }
            });
        }
        if let Some(share) = combined {
            self.shares.insert(parent, share);
        }
    }

    /// Forgets Gaussians that MonoGS removed on its own. They are not charged to Amari's certificate.
    pub fn forget(&mut self, id: GaussianId) {
        self.shares.remove(&id);
    }
}

/// Drops the most redundant view: the one closest in position and orientation to another.
pub fn most_redundant(views: &HashMap<ViewId, ReferenceView>, keep: &[ViewId]) -> Option<ViewId> {
    let mut candidates: Vec<ViewId> = views.keys().filter(|v| !keep.contains(v)).copied().collect();
    candidates.sort_unstable();
    let distance = |a: &ReferenceView, b: &ReferenceView| {
        let baseline = (a.camera.pose.center() - b.camera.pose.center()).norm();
        baseline / a.median_depth.min(b.median_depth) + a.camera.pose.angle_to(&b.camera.pose)
    };
    candidates
        .into_iter()
        .map(|v| {
            let nearest = views
                .iter()
                .filter(|(&other, _)| other != v)
                .map(|(_, other)| distance(&views[&v], other))
                .fold(f64::INFINITY, f64::min);
            (nearest, v)
        })
        .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        .map(|(_, v)| v)
}
