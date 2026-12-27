//! Pose observability from a 6x6 information matrix.

use nalgebra::{Matrix6, SymmetricEigen, Vector6};
use serde::{Deserialize, Serialize};

pub type Info6 = Matrix6<f64>;

/// Gaussian prior on the pose error at the start of tracking.
///
/// MonoGS initialises a frame at the previous pose, so the inter-frame motion bounds the error.
/// Translation is relative to the median scene depth. The prior doubles as the regulariser `eps I`: a
/// direction that images constrain less than the motion prior counts as unobserved.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PosePrior {
    pub translation: f64,
    pub rotation: f64,
}

impl Default for PosePrior {
    fn default() -> Self {
        Self { translation: 0.05, rotation: 0.05 }
    }
}

impl PosePrior {
    pub fn information(&self) -> Info6 {
        let (t, r) = (self.translation.powi(-2), self.rotation.powi(-2));
        Info6::from_diagonal(&Vector6::new(t, t, t, r, r, r))
    }
}

/// Expresses translation in units of the median depth, so that all six directions are dimensionless
/// and comparable. Eigenvalues of the raw matrix would mix 1/m^2 with 1/rad^2.
pub fn normalize(f: &Info6, median_depth: f64) -> Info6 {
    let d = Vector6::new(median_depth, median_depth, median_depth, 1.0, 1.0, 1.0);
    Info6::from_fn(|i, j| f[(i, j)] * d[i] * d[j])
}

/// Information along one unit direction of the normalised pose space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Direction {
    pub direction: Vector6<f64>,
    /// `v^T F v`: information if the other five directions were known.
    pub conditional: f64,
    /// `1 / (v^T F^-1 v)`: information when they are estimated too. Never larger.
    pub marginal: f64,
}

/// Summary of a normalised pose information matrix, without the prior except where stated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Observability {
    /// Ascending.
    pub eigenvalues: [f64; 6],
    /// Unit direction of the smallest eigenvalue.
    pub weakest: Vector6<f64>,
    /// Numerical rank: eigenvalues above `6 eps lambda_max`. A statement about arithmetic.
    pub rank: usize,
    /// Directions that images constrain better than the motion prior. A statement about the scene.
    pub observable: usize,
    /// `lambda_max / lambda_min`, infinite when rank deficient.
    pub condition: f64,
    /// `log det(F + prior)`.
    pub log_det: f64,
    /// Largest posterior standard deviation over all unit directions, prior included.
    pub worst_std: f64,
}

impl Observability {
    pub fn new(f: &Info6, prior: &PosePrior) -> Self {
        let symmetric = (f + f.transpose()) * 0.5;
        let eigen = SymmetricEigen::new(symmetric);
        let mut order: [usize; 6] = [0, 1, 2, 3, 4, 5];
        order.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
        let eigenvalues = order.map(|i| eigen.eigenvalues[i]);
        let largest = eigenvalues[5].max(0.0);
        let tolerance = 6.0 * f64::EPSILON * largest;
        let prior = prior.information();
        // Whitened by the prior, an eigenvalue above one means the data outweigh the prior.
        let scale = prior.map_diagonal(|v| 1.0 / v.sqrt());
        let relative = Info6::from_fn(|i, j| symmetric[(i, j)] * scale[i] * scale[j]);
        let posterior = (symmetric + prior).symmetric_eigenvalues();
        Self {
            eigenvalues,
            weakest: eigen.eigenvectors.column(order[0]).into(),
            rank: eigenvalues.iter().filter(|&&v| v > tolerance).count(),
            observable: relative.symmetric_eigenvalues().iter().filter(|&&v| v > 1.0).count(),
            condition: if eigenvalues[0] > tolerance { largest / eigenvalues[0] } else { f64::INFINITY },
            log_det: posterior.iter().map(|v| v.max(f64::MIN_POSITIVE).ln()).sum(),
            worst_std: posterior.min().max(f64::MIN_POSITIVE).sqrt().recip(),
        }
    }

    pub fn along(f: &Info6, direction: &Vector6<f64>) -> Option<Direction> {
        let v = direction.try_normalize(1e-12)?;
        let conditional = v.dot(&(f * v));
        let marginal = match f.cholesky() {
            Some(c) => 1.0 / v.dot(&c.solve(&v)),
            None => 0.0,
        };
        Some(Direction { direction: v, conditional, marginal })
    }
}

/// Compares information matrices against a reference through `L^-1 F L^-T`, where `L L^T` is the
/// reference plus prior.
///
/// The eigenvalues of the result are the fractions of reference information kept in each direction.
/// They do not change with the noise scale, the number of pixels or the units of the pose, which makes
/// them comparable between views where raw eigenvalues are not.
#[derive(Debug, Clone)]
pub struct Whitener {
    inverse: Info6,
    prior: Info6,
}

impl Whitener {
    pub fn new(reference: &Info6, prior: &PosePrior) -> Option<Self> {
        let prior = prior.information();
        let l = (reference + prior).cholesky()?.l();
        let inverse = l.solve_lower_triangular(&Info6::identity())?;
        Some(Self { inverse, prior })
    }

    fn whiten(&self, f: &Info6) -> Info6 {
        let w = self.inverse * f * self.inverse.transpose();
        (w + w.transpose()) * 0.5
    }

    /// Smallest fraction of posterior information kept over all directions.
    ///
    /// A value `r` means no direction's standard deviation grew by more than `1 / sqrt(r)`.
    pub fn min_retained(&self, f: &Info6) -> f64 {
        self.whiten(&(f + self.prior)).symmetric_eigenvalues().min().max(0.0)
    }

    /// `log det(reference + prior) - log det(f + prior)`.
    pub fn log_det_loss(&self, f: &Info6) -> f64 {
        -self.whiten(&(f + self.prior)).symmetric_eigenvalues().iter().map(|v| v.max(1e-12).ln()).sum::<f64>()
    }

    /// Largest share of reference information that `part` holds in any one direction.
    pub fn max_share(&self, part: &Info6) -> f64 {
        self.whiten(part).symmetric_eigenvalues().max().max(0.0)
    }

    /// Share of reference information that `part` holds, averaged over directions. To first order it is
    /// one sixth of the drop in log-determinant when `part` disappears.
    pub fn mean_share(&self, part: &Info6) -> f64 {
        self.whiten(part).trace() / 6.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use amari_core::rng::SplitMix64;

    fn random_information(rng: &mut SplitMix64, rows: usize) -> Info6 {
        (0..rows).fold(Info6::zeros(), |sum, _| {
            let j = Vector6::from_fn(|_, _| rng.normal() * 40.0);
            sum + j * j.transpose()
        })
    }

    #[test]
    fn diagonal_case_by_hand() {
        let prior = PosePrior { translation: 1.0, rotation: 1.0 };
        let f = Info6::from_diagonal(&Vector6::new(4.0, 0.0, 9.0, 1.5, 0.5, 100.0));
        let o = Observability::new(&f, &prior);
        assert_eq!(o.rank, 5);
        assert_eq!(o.observable, 4);
        assert!(o.condition.is_infinite());
        assert!((o.eigenvalues[5] - 100.0).abs() < 1e-9);
        assert!((o.weakest[1].abs() - 1.0).abs() < 1e-9);
        assert!((o.worst_std - 1.0).abs() < 1e-9);
        let expected: f64 = [5.0f64, 1.0, 10.0, 2.5, 1.5, 101.0].iter().map(|v| v.ln()).sum();
        assert!((o.log_det - expected).abs() < 1e-9);
    }

    #[test]
    fn marginal_information_never_exceeds_conditional() {
        let mut rng = SplitMix64::new(5);
        for _ in 0..50 {
            let f = random_information(&mut rng, 12);
            let d = Observability::along(&f, &Vector6::from_fn(|_, _| rng.normal())).unwrap();
            assert!(d.marginal <= d.conditional * (1.0 + 1e-9));
            assert!(d.marginal > 0.0);
        }
        assert!(Observability::along(&Info6::identity(), &Vector6::zeros()).is_none());
    }

    #[test]
    fn retained_fraction_ignores_units_and_noise_scale() {
        let mut rng = SplitMix64::new(6);
        let weak = PosePrior { translation: 1e6, rotation: 1e6 };
        for _ in 0..50 {
            let kept = random_information(&mut rng, 10);
            let full = kept + random_information(&mut rng, 4);
            let expected = Whitener::new(&full, &weak).unwrap().min_retained(&kept);
            let change = Info6::from_fn(|i, j| rng.normal() + if i == j { 4.0 } else { 0.0 });
            let map = |f: &Info6| change.transpose() * f * change * 7.3;
            let actual = Whitener::new(&map(&full), &weak).unwrap().min_retained(&map(&kept));
            assert!((expected - actual).abs() < 1e-6, "{expected} {actual}");
            assert!((0.0..=1.0 + 1e-9).contains(&expected));
        }
    }

    #[test]
    fn retained_fraction_bounds_the_growth_of_every_standard_deviation() {
        let mut rng = SplitMix64::new(7);
        let prior = PosePrior::default();
        for _ in 0..50 {
            let kept = random_information(&mut rng, 8);
            let full = kept + random_information(&mut rng, 8);
            let r = Whitener::new(&full, &prior).unwrap().min_retained(&kept);
            let p = prior.information();
            let (before, after) = ((full + p).try_inverse().unwrap(), (kept + p).try_inverse().unwrap());
            for _ in 0..20 {
                let v = Vector6::from_fn(|_, _| rng.normal());
                let growth = (v.dot(&(after * v)) / v.dot(&(before * v))).sqrt();
                assert!(growth <= 1.0 / r.sqrt() + 1e-9);
            }
        }
    }

    #[test]
    fn a_missing_direction_does_not_break_the_whitener() {
        let f = Info6::from_diagonal(&Vector6::new(1e6, 0.0, 1e6, 1e6, 1e6, 1e6));
        let w = Whitener::new(&f, &PosePrior::default()).unwrap();
        assert!((w.min_retained(&f) - 1.0).abs() < 1e-9);
        assert!(w.log_det_loss(&f).abs() < 1e-9);
    }
}
