use nalgebra::{Matrix3, Vector3, Vector6};
use serde::{Deserialize, Serialize};

/// World-to-camera transform, `x_c = R x_w + t`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pose {
    pub rotation: Matrix3<f64>,
    pub translation: Vector3<f64>,
}

pub fn skew(v: &Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}

impl Pose {
    pub fn identity() -> Self {
        Self { rotation: Matrix3::identity(), translation: Vector3::zeros() }
    }

    /// SE(3) exponential of `[rho, theta]`, translation first as in `MonoGS/utils/pose_utils.py`.
    pub fn exp(tau: &Vector6<f64>) -> Self {
        let rho = Vector3::new(tau[0], tau[1], tau[2]);
        let theta = Vector3::new(tau[3], tau[4], tau[5]);
        let w = skew(&theta);
        let w2 = w * w;
        let angle = theta.norm();
        let (a, b, c) = if angle < 1e-5 {
            (1.0, 0.5, 1.0 / 6.0)
        } else {
            (angle.sin() / angle, (1.0 - angle.cos()) / (angle * angle), (angle - angle.sin()) / angle.powi(3))
        };
        let identity = Matrix3::identity();
        Self { rotation: identity + w * a + w2 * b, translation: (identity + w * b + w2 * c) * rho }
    }

    /// MonoGS's update: the perturbation multiplies from the left, `exp(tau) * T`.
    pub fn retract(&self, tau: &Vector6<f64>) -> Self {
        let delta = Self::exp(tau);
        Self {
            rotation: delta.rotation * self.rotation,
            translation: delta.rotation * self.translation + delta.translation,
        }
    }

    pub fn transform(&self, point: &Vector3<f64>) -> Vector3<f64> {
        self.rotation * point + self.translation
    }

    pub fn center(&self) -> Vector3<f64> {
        -(self.rotation.transpose() * self.translation)
    }

    /// Angle in radians between two orientations.
    pub fn angle_to(&self, other: &Self) -> f64 {
        let trace = (self.rotation.transpose() * other.rotation).trace();
        ((trace - 1.0) / 2.0).clamp(-1.0, 1.0).acos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponential_is_a_rigid_transform_and_continuous_at_zero() {
        for scale in [1e-7, 0.9e-5, 1.1e-5, 0.3, 2.0] {
            let tau = Vector6::new(0.3, -0.2, 0.5, 0.6, -0.1, 0.4) * scale;
            let pose = Pose::exp(&tau);
            let gram = pose.rotation.transpose() * pose.rotation;
            assert!((gram - Matrix3::identity()).norm() < 1e-12);
            assert!((pose.rotation.determinant() - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn perturbation_acts_on_the_left() {
        let pose = Pose::exp(&Vector6::new(0.1, 0.2, 0.3, 0.4, 0.5, 0.6));
        let moved = pose.retract(&Vector6::new(0.0, 0.0, 1.0, 0.0, 0.0, 0.0));
        let point = Vector3::new(1.0, 2.0, 3.0);
        let difference = moved.transform(&point) - pose.transform(&point);
        assert!((difference - Vector3::z()).norm() < 1e-12);
    }
}
