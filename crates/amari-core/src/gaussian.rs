use nalgebra::{Matrix3, Quaternion, SymmetricEigen, UnitQuaternion, Vector3};
use serde::{Deserialize, Serialize};

/// Stable identity of a Gaussian. MonoGS has none: its rows shift on every prune and densification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GaussianId(pub u64);

/// A Gaussian in activated form: linear scales, unit quaternion, opacity in (0, 1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gaussian {
    pub id: GaussianId,
    pub position: [f32; 3],
    pub scale: [f32; 3],
    /// (w, x, y, z)
    pub rotation: [f32; 4],
    pub opacity: f32,
    /// Spherical-harmonic coefficients as MonoGS stores them, DC first.
    pub appearance: Vec<f32>,
    /// Keyframe that created it (`unique_kfIDs` in MonoGS).
    pub keyframe: i32,
}

impl Gaussian {
    /// Bytes MonoGS needs for the optimised parameters alone.
    pub fn parameter_bytes(&self) -> usize {
        4 * (3 + 3 + 4 + 1 + self.appearance.len())
    }

    pub fn mean(&self) -> Vector3<f64> {
        Vector3::new(self.position[0] as f64, self.position[1] as f64, self.position[2] as f64)
    }

    pub fn covariance(&self) -> Matrix3<f64> {
        let [w, x, y, z] = self.rotation.map(f64::from);
        let r = UnitQuaternion::from_quaternion(Quaternion::new(w, x, y, z)).to_rotation_matrix();
        let s = Vector3::new(self.scale[0] as f64, self.scale[1] as f64, self.scale[2] as f64);
        r.matrix() * Matrix3::from_diagonal(&s.component_mul(&s)) * r.matrix().transpose()
    }

    /// Scale and rotation that reproduce a covariance.
    pub fn factor_covariance(covariance: &Matrix3<f64>) -> ([f32; 3], [f32; 4]) {
        let eigen = SymmetricEigen::new((covariance + covariance.transpose()) * 0.5);
        let mut basis = eigen.eigenvectors;
        if basis.determinant() < 0.0 {
            let flipped = -basis.column(0);
            basis.set_column(0, &flipped);
        }
        let q = UnitQuaternion::from_matrix(&basis);
        let scale = eigen.eigenvalues.map(|v| v.max(1e-14).sqrt() as f32);
        ([scale[0], scale[1], scale[2]], [q.w as f32, q.i as f32, q.j as f32, q.k as f32])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn covariance_factorisation_round_trip() {
        let g = Gaussian {
            id: GaussianId(0),
            position: [0.0; 3],
            scale: [0.1, 0.02, 0.3],
            rotation: [0.5, -0.5, 0.1, 0.7],
            opacity: 0.8,
            appearance: vec![0.0; 3],
            keyframe: 0,
        };
        let covariance = g.covariance();
        let (scale, rotation) = Gaussian::factor_covariance(&covariance);
        let rebuilt = Gaussian { scale, rotation, ..g }.covariance();
        assert!((covariance - rebuilt).norm() < 1e-7 * covariance.norm().max(1.0));
    }
}
