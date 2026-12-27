//! Jacobians for the left perturbation `T <- exp([rho, theta]) T` that MonoGS uses.

use amari_core::{pose::skew, Intrinsics};
use nalgebra::{Matrix2x3, Matrix3x6, RowVector2, RowVector6, Vector3};

/// d x_c / d tau = [I | -[x_c]_x].
pub fn point_jacobian(p: &Vector3<f64>) -> Matrix3x6<f64> {
    let mut j = Matrix3x6::zeros();
    j.fixed_view_mut::<3, 3>(0, 0).fill_with_identity();
    j.fixed_view_mut::<3, 3>(0, 3).copy_from(&-skew(p));
    j
}

/// d pi(x_c) / d x_c in pixels.
pub fn projection_jacobian(k: &Intrinsics, p: &Vector3<f64>) -> Matrix2x3<f64> {
    let iz = 1.0 / p.z;
    Matrix2x3::new(k.fx * iz, 0.0, -k.fx * p.x * iz * iz, 0.0, k.fy * iz, -k.fy * p.y * iz * iz)
}

/// Motion of a surface point's pixel, d pi / d tau.
pub fn flow_jacobian(k: &Intrinsics, p: &Vector3<f64>) -> nalgebra::Matrix2x6<f64> {
    projection_jacobian(k, p) * point_jacobian(p)
}

/// d I(u) / d tau at a fixed pixel. Moving the surface by `du` brings the value from `u - du`, hence
/// the minus sign.
pub fn photometric_row(gradient: &RowVector2<f64>, flow: &nalgebra::Matrix2x6<f64>) -> RowVector6<f64> {
    -(gradient * flow)
}

/// d D(u) / d tau at a fixed pixel: the surface point's own change in depth minus image transport.
pub fn depth_row(gradient: &RowVector2<f64>, flow: &nalgebra::Matrix2x6<f64>, p: &Vector3<f64>) -> RowVector6<f64> {
    point_jacobian(p).row(2) - gradient * flow
}

#[cfg(test)]
mod tests {
    use super::*;
    use amari_core::{rng::SplitMix64, Pose};
    use nalgebra::Vector6;

    const K: Intrinsics = Intrinsics { fx: 517.0, fy: 516.0, cx: 318.0, cy: 255.0, width: 640, height: 480 };

    #[test]
    fn flow_matches_finite_differences_of_the_monogs_update() {
        let mut rng = SplitMix64::new(1);
        for _ in 0..200 {
            let pose = Pose::exp(&Vector6::from_fn(|_, _| rng.uniform(-0.5, 0.5)));
            let camera_point = K.backproject(rng.uniform(0.0, 640.0), rng.uniform(0.0, 480.0), rng.uniform(0.5, 5.0));
            let world = pose.rotation.transpose() * (camera_point - pose.translation);
            let analytic = flow_jacobian(&K, &camera_point);
            for k in 0..6 {
                let h = 1e-6;
                let mut tau = Vector6::zeros();
                tau[k] = h;
                let plus = K.project(&pose.retract(&tau).transform(&world));
                let minus = K.project(&pose.retract(&-tau).transform(&world));
                let numeric = (plus - minus) / (2.0 * h);
                assert!((numeric - analytic.column(k)).norm() < 1e-4 * (1.0 + numeric.norm()));
            }
        }
    }

    /// Renders a textured plane analytically, so image and depth derivatives have a ground truth.
    #[test]
    fn photometric_and_depth_rows_match_a_rendered_plane() {
        let normal = Vector3::new(0.2, -0.3, 1.0).normalize();
        let offset = 2.0;
        let texture = |p: &Vector3<f64>| (3.0 * p.x).sin() * (2.0 * p.y + 0.5).cos() + 0.3 * p.z;
        let render = |pose: &Pose, u: f64, v: f64| {
            let ray = pose.rotation.transpose() * K.backproject(u, v, 1.0);
            let center = pose.center();
            let depth = (offset - normal.dot(&center)) / normal.dot(&ray);
            (texture(&(center + ray * depth)), depth)
        };
        let mut rng = SplitMix64::new(2);
        for _ in 0..100 {
            let pose = Pose::exp(&Vector6::from_fn(|_, _| rng.uniform(-0.2, 0.2)));
            let (u, v) = (rng.uniform(50.0, 590.0), rng.uniform(50.0, 430.0));
            let h = 1e-3;
            let gradient = |channel: fn((f64, f64)) -> f64| {
                RowVector2::new(
                    (channel(render(&pose, u + h, v)) - channel(render(&pose, u - h, v))) / (2.0 * h),
                    (channel(render(&pose, u, v + h)) - channel(render(&pose, u, v - h))) / (2.0 * h),
                )
            };
            let (_, depth) = render(&pose, u, v);
            let point = K.backproject(u, v, depth);
            let flow = flow_jacobian(&K, &point);
            let photometric = photometric_row(&gradient(|r| r.0), &flow);
            let geometric = depth_row(&gradient(|r| r.1), &flow, &point);
            for k in 0..6 {
                let mut tau = Vector6::zeros();
                tau[k] = 1e-6;
                let (ip, dp) = render(&pose.retract(&tau), u, v);
                let (im, dm) = render(&pose.retract(&-tau), u, v);
                assert!(((ip - im) / 2e-6 - photometric[k]).abs() < 1e-3);
                assert!(((dp - dm) / 2e-6 - geometric[k]).abs() < 1e-3);
            }
        }
    }
}
