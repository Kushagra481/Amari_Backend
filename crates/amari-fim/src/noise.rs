//! Measurement noise. MonoGS minimises an L1 loss, whose likelihood is a Laplace distribution.

use serde::{Deserialize, Serialize};

/// Scale `b` of a zero-mean Laplace distribution from the median absolute residual, which is `b ln 2`.
///
/// The median tolerates the outliers (occlusions, moving objects) that the mean, the maximum
/// likelihood estimate, does not.
pub fn laplace_scale(absolute_residuals: &mut [f32]) -> Option<f64> {
    if absolute_residuals.is_empty() {
        return None;
    }
    let middle = absolute_residuals.len() / 2;
    let (_, median, _) = absolute_residuals.select_nth_unstable_by(middle, f32::total_cmp);
    Some(*median as f64 / std::f64::consts::LN_2)
}

/// Noise used to weight one frame's residuals.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NoiseModel {
    /// Laplace scale of a colour channel, in intensity units of [0, 1].
    pub photometric: f64,
    /// Laplace scale of depth in metres. Infinite when depth is not used.
    pub depth: f64,
    /// How many neighbouring residuals carry the information of one independent residual.
    pub correlation: f64,
}

/// Integrated autocorrelation of a residual image, assuming a separable first-order process.
///
/// Neighbouring residuals are correlated, so summing them as independent overstates the information.
/// For lag-one correlation `r` along an axis, `(1 + r) / (1 - r)` samples are worth one.
pub fn correlation_factor(residual: &[f32], valid: &[bool], width: usize) -> f64 {
    let mut sums = [0.0f64; 3]; // variance, horizontal and vertical covariance
    let mut counts = [0usize; 3];
    let mean = {
        let (sum, n) = residual
            .iter()
            .zip(valid)
            .filter(|(_, &ok)| ok)
            .fold((0.0, 0usize), |(s, n), (&r, _)| (s + r as f64, n + 1));
        if n < 2 {
            return 1.0;
        }
        sum / n as f64
    };
    for i in 0..residual.len() {
        if !valid[i] {
            continue;
        }
        let r = residual[i] as f64 - mean;
        sums[0] += r * r;
        counts[0] += 1;
        if (i + 1) % width != 0 && valid[i + 1] {
            sums[1] += r * (residual[i + 1] as f64 - mean);
            counts[1] += 1;
        }
        if i + width < residual.len() && valid[i + width] {
            sums[2] += r * (residual[i + width] as f64 - mean);
            counts[2] += 1;
        }
    }
    let variance = sums[0] / counts[0] as f64;
    if variance <= f64::EPSILON {
        return 1.0;
    }
    let factor = |k: usize| {
        if counts[k] == 0 {
            return 1.0;
        }
        let r = (sums[k] / counts[k] as f64 / variance).clamp(0.0, 0.98);
        (1.0 + r) / (1.0 - r)
    };
    factor(1) * factor(2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use amari_core::rng::SplitMix64;

    #[test]
    fn scale_survives_outliers() {
        let mut rng = SplitMix64::new(3);
        let mut residuals: Vec<f32> = (0..20_000).map(|_| rng.laplace(0.05).abs() as f32).collect();
        let clean = laplace_scale(&mut residuals.clone()).unwrap();
        assert!((clean - 0.05).abs() < 0.002);
        residuals.iter_mut().take(1000).for_each(|r| *r = 5.0);
        assert!((laplace_scale(&mut residuals).unwrap() - 0.05).abs() < 0.006);
        assert_eq!(laplace_scale(&mut []), None);
    }

    #[test]
    fn correlation_of_white_and_smoothed_noise() {
        let mut rng = SplitMix64::new(4);
        let (w, h) = (200, 200);
        let white: Vec<f32> = (0..w * h).map(|_| rng.normal() as f32).collect();
        let valid = vec![true; w * h];
        assert!(correlation_factor(&white, &valid, w) < 1.1);
        // A first-order process along each row with r = 0.5 has a factor of 3.
        let mut smooth = white.clone();
        for y in 0..h {
            for x in 1..w {
                smooth[y * w + x] = 0.5 * smooth[y * w + x - 1] + white[y * w + x];
            }
        }
        let factor = correlation_factor(&smooth, &valid, w);
        assert!((factor - 3.0).abs() < 0.3, "{factor}");
    }
}
