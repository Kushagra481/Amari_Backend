//! Moment-matched merging of two Gaussians.

use amari_core::{Gaussian, GaussianId};
use nalgebra::Matrix3;

/// Zeroth-order spherical-harmonic basis value, as in MonoGS's `sh_utils`.
const SH_C0: f32 = 0.282_094_8;

/// Largest accepted value of [`merge_cost`]: `ln(2) / 2`.
///
/// For two equal Gaussians `d` standard deviations apart the cost is `ln(1 + d^2 / 4) / 2`. An equal
/// mixture has a single mode exactly when `d <= 2`, where the cost reaches this value. Pairs beyond it
/// are two visible blobs, not one.
pub const MAX_MERGE_COST: f64 = std::f64::consts::LN_2 / 2.0;

/// Projected area up to a constant, averaged over viewing directions.
fn area(covariance: &Matrix3<f64>) -> f64 {
    covariance.determinant().max(0.0).cbrt()
}

fn mass(g: &Gaussian) -> f64 {
    g.opacity as f64 * area(&g.covariance())
}

fn moments(a: &Gaussian, b: &Gaussian) -> (f64, nalgebra::Vector3<f64>, Matrix3<f64>) {
    let (ma, mb) = (mass(a), mass(b));
    let wa = if ma + mb > 0.0 { ma / (ma + mb) } else { 0.5 };
    let wb = 1.0 - wa;
    let mean = a.mean() * wa + b.mean() * wb;
    let (da, db) = (a.mean() - mean, b.mean() - mean);
    let covariance = (a.covariance() + da * da.transpose()) * wa + (b.covariance() + db * db.transpose()) * wb;
    (wa, mean, covariance)
}

/// Runnalls' upper bound on the Kullback-Leibler divergence between the pair and its merger, per unit
/// of mass. Zero for coincident identical Gaussians.
pub fn merge_cost(a: &Gaussian, b: &Gaussian) -> f64 {
    let (wa, _, covariance) = moments(a, b);
    let log_det = |m: &Matrix3<f64>| m.determinant().max(f64::MIN_POSITIVE).ln();
    0.5 * (log_det(&covariance) - wa * log_det(&a.covariance()) - (1.0 - wa) * log_det(&b.covariance()))
}

/// Largest channel difference of the view-independent colour, in [0, 1] intensity units.
pub fn color_distance(a: &Gaussian, b: &Gaussian) -> f64 {
    a.appearance.iter().zip(&b.appearance).take(3).map(|(x, y)| ((x - y) * SH_C0).abs() as f64).fold(0.0, f64::max)
}

/// Replaces two Gaussians by one with the same mean, spread, colour and rendered mass.
///
/// Opacity is averaged, not summed: MonoGS prunes anything below its opacity threshold at the next
/// densification, so a merger spread thin would simply disappear. Mass is conserved by shrinking the
/// footprint instead when the matched covariance would cover more than the pair did.
pub fn merge(id: GaussianId, a: &Gaussian, b: &Gaussian) -> Gaussian {
    let (wa, mean, covariance) = moments(a, b);
    let mix = |x: f32, y: f32| (wa * x as f64 + (1.0 - wa) * y as f64) as f32;
    let opacity = mix(a.opacity, b.opacity).max(a.opacity.min(b.opacity));
    let target = (mass(a) + mass(b)) / opacity as f64;
    let shrink = (target / area(&covariance).max(f64::MIN_POSITIVE)).min(1.0);
    let (scale, rotation) = Gaussian::factor_covariance(&(covariance * shrink));
    Gaussian {
        id,
        position: [mean.x as f32, mean.y as f32, mean.z as f32],
        scale,
        rotation,
        opacity,
        appearance: a.appearance.iter().zip(&b.appearance).map(|(&x, &y)| mix(x, y)).collect(),
        keyframe: a.keyframe.max(b.keyframe),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blob(id: u64, x: f32, scale: f32) -> Gaussian {
        Gaussian {
            id: GaussianId(id),
            position: [x, 0.0, 0.0],
            scale: [scale; 3],
            rotation: [1.0, 0.0, 0.0, 0.0],
            opacity: 0.8,
            appearance: vec![0.5, 0.2, -0.1],
            keyframe: 3,
        }
    }

    #[test]
    fn cost_reaches_the_limit_at_the_unimodality_boundary() {
        assert!(merge_cost(&blob(0, 0.0, 0.1), &blob(1, 0.0, 0.1)).abs() < 1e-6);
        let at_boundary = merge_cost(&blob(0, 0.0, 0.1), &blob(1, 0.2, 0.1));
        assert!((at_boundary - MAX_MERGE_COST).abs() < 1e-5);
        assert!(merge_cost(&blob(0, 0.0, 0.1), &blob(1, 0.3, 0.1)) > MAX_MERGE_COST);
    }

    #[test]
    fn merging_keeps_the_centroid_and_never_creates_mass() {
        let (a, b) = (blob(0, 0.0, 0.1), blob(1, 0.15, 0.05));
        let m = merge(GaussianId(9), &a, &b);
        let centroid = (mass(&a) * 0.0 + mass(&b) * 0.15) / (mass(&a) + mass(&b));
        assert!((m.position[0] as f64 - centroid).abs() < 1e-6);
        assert!(mass(&m) <= mass(&a) + mass(&b) + 1e-9);
        assert!(m.opacity >= 0.8 - 1e-6);
        assert_eq!(m.keyframe, 3);
        assert!((m.appearance[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn merging_flat_gaussians_stays_flat() {
        let flat = |id, x| Gaussian { scale: [0.1, 0.1, 0.001], ..blob(id, x, 0.1) };
        let m = merge(GaussianId(9), &flat(0, 0.0), &flat(1, 0.1));
        let thinnest = m.scale.iter().cloned().fold(f32::MAX, f32::min);
        assert!(thinnest < 0.0015, "{:?}", m.scale);
    }
}
