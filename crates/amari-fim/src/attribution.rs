//! How much pose information survives when Gaussians are removed.
//!
//! A pixel blends several Gaussians with normalised weights `w_pi`. Its Jacobian is linear in them, so
//! after removing a set `S` it scales by `1 - w_p(S)` and the information by the square:
//!
//! ```text
//! F(S) = sum_p (1 - w_p(S))^2 F_p
//! ```
//!
//! The square makes contributions interact: two Gaussians covering the same pixels are worth less
//! together than the sum of their separate removal costs. For `0 <= w <= 1`,
//! `1 - 2w <= (1 - w)^2 <= 1 - w`, hence with `A_i = sum_p w_pi F_p`
//!
//! ```text
//! F - 2 A(S)  <=  F(S)  <=  F - A(S),        A(S) = sum_{i in S} A_i
//! ```
//!
//! in the positive-semidefinite order. The `A_i` do add up, so the lower bound certifies any set
//! without assuming that its members are independent.

use amari_core::Info8;

/// Pixels with their blending weights per group. Exact but memory-hungry: for tests and simulation.
#[derive(Debug, Clone, Default)]
pub struct GroupedPixels {
    pub information: Vec<Info8>,
    /// Per pixel, (group index, normalised weight).
    pub weights: Vec<Vec<(usize, f64)>>,
}

impl GroupedPixels {
    pub fn total(&self) -> Info8 {
        self.information.iter().sum()
    }

    /// `F(S)` from the quadratic model.
    pub fn without(&self, removed: &dyn Fn(usize) -> bool) -> Info8 {
        self.information
            .iter()
            .zip(&self.weights)
            .map(|(f, weights)| {
                let gone: f64 = weights.iter().filter(|(g, _)| removed(*g)).map(|(_, w)| w).sum();
                f * (1.0 - gone.min(1.0)).powi(2)
            })
            .sum()
    }

    /// `A_i` for every group.
    pub fn attribution(&self, groups: usize) -> Vec<Info8> {
        let mut out = vec![Info8::zeros(); groups];
        for (f, weights) in self.information.iter().zip(&self.weights) {
            for &(g, w) in weights {
                out[g] += f * w;
            }
        }
        out
    }
}

/// Lower and upper bound on the information left after removing Gaussians whose attribution sums to
/// `removed`. The lower bound can be indefinite, in which case it certifies nothing.
pub fn retained_information(total: &Info8, removed: &Info8) -> (Info8, Info8) {
    (total - removed * 2.0, total - removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::information::marginal_pose;
    use amari_core::rng::SplitMix64;
    use nalgebra::SVector;

    fn scene(rng: &mut SplitMix64, pixels: usize, groups: usize) -> GroupedPixels {
        let mut out = GroupedPixels::default();
        for _ in 0..pixels {
            let j = SVector::<f64, 8>::from_fn(|_, _| rng.normal());
            out.information.push(j * j.transpose());
            let mut left = 1.0;
            let mut weights = Vec::new();
            for _ in 0..3 {
                let w = left * rng.uniform(0.2, 0.9);
                left -= w;
                weights.push(((rng.next_u64() % groups as u64) as usize, w));
            }
            weights.push(((rng.next_u64() % groups as u64) as usize, left));
            out.weights.push(weights);
        }
        out
    }

    #[test]
    fn attributions_sum_to_the_total() {
        let mut rng = SplitMix64::new(8);
        let s = scene(&mut rng, 300, 20);
        let sum: Info8 = s.attribution(20).iter().sum();
        assert!((sum - s.total()).norm() < 1e-9 * s.total().norm());
    }

    #[test]
    fn bounds_hold_for_random_sets_before_and_after_marginalisation() {
        let mut rng = SplitMix64::new(9);
        for _ in 0..40 {
            let s = scene(&mut rng, 200, 12);
            let attribution = s.attribution(12);
            let mask: Vec<bool> = (0..12).map(|_| rng.uniform(0.0, 1.0) < 0.3).collect();
            let removed: Info8 = attribution.iter().zip(&mask).filter(|(_, &m)| m).map(|(a, _)| a).sum();
            let exact = s.without(&|g| mask[g]);
            let (lower, upper) = retained_information(&s.total(), &removed);
            let tolerance = -1e-9 * s.total().norm();
            assert!((exact - lower).symmetric_eigenvalues().min() > tolerance);
            assert!((upper - exact).symmetric_eigenvalues().min() > tolerance);
            // The Schur complement is monotone, so the bound survives marginalising exposure.
            if let Some(low) = marginal_pose(&lower) {
                let gap = marginal_pose(&exact).unwrap() - low;
                assert!(gap.symmetric_eigenvalues().min() > tolerance);
            }
        }
    }

    #[test]
    fn overlapping_groups_are_not_additive() {
        // Two groups share every pixel equally: removing either keeps a quarter, removing both nothing.
        let f = Info8::identity();
        let s = GroupedPixels { information: vec![f; 10], weights: vec![vec![(0, 0.5), (1, 0.5)]; 10] };
        let loss = |r: &dyn Fn(usize) -> bool| (s.total() - s.without(r))[(0, 0)];
        let single = loss(&|g| g == 0);
        assert!((single - 7.5).abs() < 1e-12);
        assert!((loss(&|_| true) - 10.0).abs() < 1e-12);
        assert!(2.0 * single > loss(&|_| true));
    }
}
