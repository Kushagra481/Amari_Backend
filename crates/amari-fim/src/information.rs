//! Per-pixel information of the MonoGS tracking residual.

use amari_core::{error::check_len, Error, Info8, Intrinsics, Result, PACKED};
use nalgebra::{Matrix2, Matrix6, Matrix6x2, RowVector2, SVector};
use rayon::prelude::*;

use crate::jacobian::{depth_row, flow_jacobian, photometric_row};
use crate::noise::{correlation_factor, laplace_scale, NoiseModel};

/// Pixels with less accumulated opacity show mostly background and define no surface point.
const MIN_OPACITY: f32 = 0.5;
/// MonoGS's own gate for the depth residual (`get_loss_tracking_rgbd`).
const DEPTH_OPACITY: f32 = 0.95;
const MIN_DEPTH: f32 = 0.01;
/// Relative depth change per pixel beyond which a pixel straddles two surfaces. The transport model
/// assumes one surface, and there the depth gradient would report information that does not exist.
const MAX_DEPTH_SLOPE: f64 = 0.05;
/// Floors keep a perfectly rendered synthetic frame from claiming infinite information.
const MIN_PHOTOMETRIC_SCALE: f64 = 1.0 / 255.0;
const MIN_DEPTH_SCALE: f64 = 1e-3;

/// One tracked frame as MonoGS sees it. Images are row-major; colour is planar (3 x H x W).
#[derive(Debug, Clone, Copy)]
pub struct Frame<'a> {
    pub intrinsics: Intrinsics,
    /// Rendered colour before exposure compensation.
    pub color: &'a [f32],
    /// Rendered depth, accumulated as `sum alpha T z` and therefore scaled by opacity.
    pub depth: &'a [f32],
    pub opacity: &'a [f32],
    pub target: &'a [f32],
    /// Sensor depth in metres; empty for monocular input.
    pub target_depth: &'a [f32],
    /// Pixels in MonoGS's photometric loss (gradient mask and boundary threshold).
    pub mask: &'a [bool],
    pub exposure: [f64; 2],
}

#[derive(Debug, Clone)]
pub struct PixelInformation {
    /// `F_p` per pixel, planar (36 x H x W).
    pub planes: Vec<f32>,
    pub total: Info8,
    pub noise: NoiseModel,
    pub median_depth: f64,
    /// Pixels that contribute.
    pub pixels: usize,
    /// Absolute photometric residual, averaged over channels.
    pub residual: Vec<f32>,
}

fn central(values: &[f32], x: usize, y: usize, w: usize) -> RowVector2<f64> {
    let i = y * w + x;
    RowVector2::new(
        (values[i + 1] as f64 - values[i - 1] as f64) * 0.5,
        (values[i + w] as f64 - values[i - w] as f64) * 0.5,
    )
}

/// Evaluates `F_p = J_p^T W_p J_p` for every pixel, over pose and exposure.
pub fn pixel_information(frame: &Frame) -> Result<PixelInformation> {
    let k = frame.intrinsics;
    k.validate()?;
    let (w, h) = (k.width, k.height);
    let n = w * h;
    check_len("color", 3 * n, frame.color.len())?;
    check_len("target", 3 * n, frame.target.len())?;
    check_len("depth", n, frame.depth.len())?;
    check_len("opacity", n, frame.opacity.len())?;
    check_len("mask", n, frame.mask.len())?;
    let has_depth = !frame.target_depth.is_empty();
    if has_depth {
        check_len("target_depth", n, frame.target_depth.len())?;
    }
    if w < 3 || h < 3 {
        return Err(Error::Invalid { what: "frame", reason: format!("{w}x{h} has no interior") });
    }

    let gain = frame.exposure[0].exp();
    let offset = frame.exposure[1];
    let usable = |i: usize| {
        frame.opacity[i] >= MIN_OPACITY
            && frame.depth[i].is_finite()
            && frame.depth[i] > MIN_DEPTH
            && (0..3).all(|c| frame.color[c * n + i].is_finite())
    };
    let photometric: Vec<bool> = (0..n).map(|i| frame.mask[i] && usable(i)).collect();
    let signed: Vec<f32> = (0..n)
        .map(|i| {
            let sum: f64 =
                (0..3).map(|c| gain * frame.color[c * n + i] as f64 + offset - frame.target[c * n + i] as f64).sum();
            (sum / 3.0) as f32
        })
        .collect();
    let residual: Vec<f32> = (0..n)
        .map(|i| {
            let sum: f64 = (0..3)
                .map(|c| (gain * frame.color[c * n + i] as f64 + offset - frame.target[c * n + i] as f64).abs())
                .sum();
            (sum / 3.0) as f32
        })
        .collect();
    let geometric: Vec<bool> = (0..n)
        .map(|i| {
            has_depth
                && usable(i)
                && frame.opacity[i] > DEPTH_OPACITY
                && frame.target_depth[i] > MIN_DEPTH
                && frame.target_depth[i].is_finite()
        })
        .collect();

    let select =
        |keep: &[bool], value: &dyn Fn(usize) -> f32| -> Vec<f32> { (0..n).filter(|&i| keep[i]).map(value).collect() };
    let b_color =
        laplace_scale(&mut select(&photometric, &|i| residual[i])).unwrap_or(f64::INFINITY).max(MIN_PHOTOMETRIC_SCALE);
    let b_depth = laplace_scale(&mut select(&geometric, &|i| (frame.depth[i] - frame.target_depth[i]).abs()))
        .unwrap_or(f64::INFINITY)
        .max(MIN_DEPTH_SCALE);
    let correlation = correlation_factor(&signed, &photometric, w);
    let mut surface = select(&photometric, &|i| frame.depth[i] / frame.opacity[i]);
    let median_depth = if surface.is_empty() {
        1.0
    } else {
        let middle = surface.len() / 2;
        *surface.select_nth_unstable_by(middle, f32::total_cmp).1 as f64
    };
    // Fisher information of a Laplace location parameter is 1 / b^2.
    let weight_color = 1.0 / (b_color * b_color * correlation);
    let weight_depth = 1.0 / (b_depth * b_depth * correlation);

    let rows: Vec<(Vec<f32>, Info8, usize)> = (1..h - 1)
        .into_par_iter()
        .map(|y| {
            let mut packed = vec![0.0f32; PACKED * w];
            let mut total = Info8::zeros();
            let mut used = 0;
            for x in 1..w - 1 {
                let i = y * w + x;
                if !photometric[i] && !geometric[i] {
                    continue;
                }
                let opacity = frame.opacity[i] as f64;
                let point = k.backproject(x as f64, y as f64, frame.depth[i] as f64 / opacity);
                let flow = flow_jacobian(&k, &point);
                let mut f = Info8::zeros();
                if photometric[i] {
                    // The loss multiplies the residual by opacity, which scales its precision.
                    let weight = weight_color * opacity * opacity;
                    for c in 0..3 {
                        let plane = &frame.color[c * n..(c + 1) * n];
                        let row = photometric_row(&central(plane, x, y, w), &flow) * gain;
                        let mut j = SVector::<f64, 8>::zeros();
                        j.fixed_rows_mut::<6>(0).copy_from(&row.transpose());
                        j[6] = gain * plane[i] as f64;
                        j[7] = 1.0;
                        f += j * j.transpose() * weight;
                    }
                }
                if geometric[i] {
                    let gradient = central(frame.depth, x, y, w);
                    if gradient.amax() <= MAX_DEPTH_SLOPE * frame.depth[i] as f64 {
                        let mut j = SVector::<f64, 8>::zeros();
                        j.fixed_rows_mut::<6>(0).copy_from(&depth_row(&gradient, &flow, &point).transpose());
                        f += j * j.transpose() * weight_depth;
                    }
                }
                if !f.iter().all(|v| v.is_finite()) {
                    continue;
                }
                total += f;
                used += 1;
                let mut e = 0;
                for a in 0..8 {
                    for b in a..8 {
                        packed[e * w + x] = f[(a, b)] as f32;
                        e += 1;
                    }
                }
            }
            (packed, total, used)
        })
        .collect();

    let mut planes = vec![0.0f32; PACKED * n];
    planes.par_chunks_mut(n).enumerate().for_each(|(e, plane)| {
        for (r, (packed, _, _)) in rows.iter().enumerate() {
            let y = r + 1;
            plane[y * w..(y + 1) * w].copy_from_slice(&packed[e * w..(e + 1) * w]);
        }
    });
    Ok(PixelInformation {
        planes,
        total: rows.iter().fold(Info8::zeros(), |sum, (_, t, _)| sum + t),
        noise: NoiseModel { photometric: b_color, depth: b_depth, correlation },
        median_depth,
        pixels: rows.iter().map(|(_, _, used)| used).sum(),
        residual,
    })
}

/// Prior precision on MonoGS's two exposure parameters. Their optimiser starts at zero and both are of
/// order one, so a unit-variance prior is uninformative yet keeps the Schur complement defined.
const EXPOSURE_PRIOR: f64 = 1.0;

/// Pose information after marginalising exposure: `F_tt - F_te (F_ee + P)^-1 F_et`.
///
/// Brightness changes that exposure could explain say nothing about the pose. Returns `None` when the
/// exposure block is not positive definite, which a difference of information matrices can cause.
pub fn marginal_pose(f: &Info8) -> Option<Matrix6<f64>> {
    let pose: Matrix6<f64> = f.fixed_view::<6, 6>(0, 0).into();
    let cross: Matrix6x2<f64> = f.fixed_view::<6, 2>(0, 6).into();
    let exposure: Matrix2<f64> = f.fixed_view::<2, 2>(6, 6) + Matrix2::identity() * EXPOSURE_PRIOR;
    let inverse = exposure.cholesky()?.inverse();
    let marginal = pose - cross * inverse * cross.transpose();
    Some((marginal + marginal.transpose()) * 0.5)
}

/// The 8x6 basis `P` with `P^T F P` equal to the marginal pose information of `f`.
///
/// Applied to one Gaussian's share it gives that share of the marginal, holding the exposure estimate
/// fixed. Used for ranking only; certificates marginalise the reduced matrix itself.
pub fn marginal_basis(f: &Info8) -> Option<nalgebra::SMatrix<f64, 8, 6>> {
    let cross: Matrix6x2<f64> = f.fixed_view::<6, 2>(0, 6).into();
    let exposure: Matrix2<f64> = f.fixed_view::<2, 2>(6, 6) + Matrix2::identity() * EXPOSURE_PRIOR;
    let inverse = exposure.cholesky()?.inverse();
    let mut basis = nalgebra::SMatrix::<f64, 8, 6>::zeros();
    basis.fixed_view_mut::<6, 6>(0, 0).fill_with_identity();
    basis.fixed_view_mut::<2, 6>(6, 0).copy_from(&-(inverse * cross.transpose()));
    Some(basis)
}

#[cfg(test)]
mod tests {
    use super::*;
    use amari_core::{rng::SplitMix64, unpack};

    fn frame_data(w: usize, h: usize, texture: impl Fn(f64, f64) -> f64) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut rng = SplitMix64::new(9);
        let mut color = vec![0.0; 3 * w * h];
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    color[c * w * h + y * w + x] = texture(x as f64, y as f64) as f32;
                }
            }
        }
        let target = color.iter().map(|v| v + rng.laplace(0.02) as f32).collect();
        (color, target, vec![2.0; w * h], vec![1.0; w * h])
    }

    fn evaluate(texture: impl Fn(f64, f64) -> f64, with_depth: bool) -> PixelInformation {
        let (w, h) = (64, 48);
        let k = Intrinsics { fx: 60.0, fy: 60.0, cx: 32.0, cy: 24.0, width: w, height: h };
        let (color, target, depth, opacity) = frame_data(w, h, texture);
        let mask = vec![true; w * h];
        pixel_information(&Frame {
            intrinsics: k,
            color: &color,
            depth: &depth,
            opacity: &opacity,
            target: &target,
            target_depth: if with_depth { &depth } else { &[] },
            mask: &mask,
            exposure: [0.0, 0.0],
        })
        .unwrap()
    }

    #[test]
    fn planes_sum_to_the_total() {
        let info = evaluate(|x, y| 0.5 + 0.2 * (0.5 * x).sin() * (0.4 * y).cos(), true);
        let n = 64 * 48;
        let sums: Vec<f32> = (0..PACKED).map(|e| info.planes[e * n..(e + 1) * n].iter().sum()).collect();
        assert!((unpack(&sums) - info.total).norm() < 1e-3 * info.total.norm());
        assert!(info.total.symmetric_eigenvalues().min() > -1e-6 * info.total.norm());
    }

    /// Vertical stripes on a fronto-parallel wall cannot reveal vertical motion.
    #[test]
    fn stripes_leave_motion_along_them_unobserved() {
        let info = evaluate(|x, _| 0.5 + 0.3 * (0.6 * x).sin(), false);
        let pose = marginal_pose(&info.total).unwrap();
        assert!(pose[(0, 0)] > 1e3);
        assert!(pose[(1, 1)] < 1e-9 * pose[(0, 0)]);
        // Sensor depth of a fronto-parallel plane adds the optical axis, still not the vertical.
        let with_depth = marginal_pose(&evaluate(|x, _| 0.5 + 0.3 * (0.6 * x).sin(), true).total).unwrap();
        assert!(with_depth[(2, 2)] > pose[(2, 2)]);
        assert!(with_depth[(1, 1)] < 1e-9 * with_depth[(0, 0)]);
    }

    #[test]
    fn exposure_marginalisation_only_removes_information() {
        let info = evaluate(|x, y| 0.5 + 0.004 * x + 0.1 * (0.5 * y).sin(), false);
        let conditional: Matrix6<f64> = info.total.fixed_view::<6, 6>(0, 0).into();
        let marginal = marginal_pose(&info.total).unwrap();
        let lost = conditional - marginal;
        assert!(lost.symmetric_eigenvalues().min() > -1e-6 * conditional.norm());
        assert!(lost.norm() > 0.0);
        let basis = marginal_basis(&info.total).unwrap();
        // P^T (F + diag(prior)) P is the marginal; the prior's own share is negligible here.
        let projected = basis.transpose() * info.total * basis;
        assert!((projected - marginal).norm() < 1e-2 * marginal.norm());
    }

    #[test]
    fn invalid_pixels_are_ignored() {
        let (w, h) = (16, 16);
        let k = Intrinsics { fx: 20.0, fy: 20.0, cx: 8.0, cy: 8.0, width: w, height: h };
        let (mut color, target, mut depth, opacity) = frame_data(w, h, |x, y| 0.1 * x + 0.05 * y);
        color[40] = f32::NAN;
        depth[60] = 0.0;
        let mask = vec![true; w * h];
        let frame = Frame {
            intrinsics: k,
            color: &color,
            depth: &depth,
            opacity: &opacity,
            target: &target,
            target_depth: &[],
            mask: &mask,
            exposure: [0.0, 0.0],
        };
        let info = pixel_information(&frame).unwrap();
        assert!(info.total.iter().all(|v| v.is_finite()));
        assert!(info.pixels < 14 * 14);
        let none = vec![false; w * h];
        let empty = pixel_information(&Frame { mask: &none, ..frame }).unwrap();
        assert_eq!(empty.pixels, 0);
        assert_eq!(empty.total, Info8::zeros());
        assert!(pixel_information(&Frame { depth: &depth[1..], ..frame }).is_err());
    }
}
