use nalgebra::SMatrix;
use serde::{Deserialize, Serialize};

use crate::{Camera, GaussianId};

/// Information about the eight parameters MonoGS optimises while tracking a frame:
/// `[rho_x, rho_y, rho_z, theta_x, theta_y, theta_z, exposure_a, exposure_b]`.
pub type Info8 = SMatrix<f64, 8, 8>;

/// Number of distinct entries of a symmetric 8x8 matrix.
pub const PACKED: usize = 36;

/// Row-major upper triangle.
pub fn pack(m: &Info8) -> [f32; PACKED] {
    let mut out = [0.0; PACKED];
    let mut k = 0;
    for i in 0..8 {
        for j in i..8 {
            out[k] = m[(i, j)] as f32;
            k += 1;
        }
    }
    out
}

pub fn unpack(values: &[f32]) -> Info8 {
    debug_assert_eq!(values.len(), PACKED);
    let mut m = Info8::zeros();
    let mut k = 0;
    for i in 0..8 {
        for j in i..8 {
            m[(i, j)] = values[k] as f64;
            m[(j, i)] = values[k] as f64;
            k += 1;
        }
    }
    m
}

/// MonoGS identifies a view by its frame index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ViewId(pub i64);

/// What one view measured about its own pose, and which Gaussians supplied it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewInformation {
    pub view: ViewId,
    pub camera: Camera,
    /// Median surface depth, used to make translation dimensionless.
    pub median_depth: f64,
    /// Number of pixels the attribution covers.
    pub pixels: f64,
    /// Median absolute photometric residual.
    pub residual: f64,
    /// `sum_p F_p`, packed.
    pub total: Vec<f32>,
    pub ids: Vec<GaussianId>,
    /// `A_i = sum_p w_pi F_p` per Gaussian, `PACKED` values each. Blending weights `w_pi` sum to one
    /// over the Gaussians of a pixel, so the `A_i` sum to `total`.
    pub attribution: Vec<f32>,
    /// Rendered pixel mass per Gaussian, `sum_p alpha_pi T_pi`.
    pub visual: Vec<f32>,
    /// Absolute photometric residual carried by each Gaussian, weighted the same way.
    pub error: Vec<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_round_trip() {
        let m = Info8::from_fn(|i, j| (i.min(j) * 8 + i.max(j)) as f64);
        assert_eq!(unpack(&pack(&m)), m);
    }
}
