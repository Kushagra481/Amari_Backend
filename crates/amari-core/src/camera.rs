use nalgebra::{Vector2, Vector3};
use serde::{Deserialize, Serialize};

use crate::{Error, Pose, Result};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Intrinsics {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub width: usize,
    pub height: usize,
}

impl Intrinsics {
    pub fn validate(&self) -> Result<()> {
        let finite = [self.fx, self.fy, self.cx, self.cy].iter().all(|v| v.is_finite());
        if !finite || self.fx <= 0.0 || self.fy <= 0.0 || self.width == 0 || self.height == 0 {
            return Err(Error::Invalid { what: "intrinsics", reason: format!("{self:?}") });
        }
        Ok(())
    }

    pub fn project(&self, p: &Vector3<f64>) -> Vector2<f64> {
        Vector2::new(self.fx * p.x / p.z + self.cx, self.fy * p.y / p.z + self.cy)
    }

    pub fn backproject(&self, u: f64, v: f64, depth: f64) -> Vector3<f64> {
        Vector3::new((u - self.cx) / self.fx * depth, (v - self.cy) / self.fy * depth, depth)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    pub pose: Pose,
    pub intrinsics: Intrinsics,
}

impl Camera {
    /// Whether a sphere may intersect the view. Conservative: it can return true for a near miss.
    ///
    /// `margin` widens the image by that fraction of its size on every side.
    pub fn sees_sphere(&self, center: &Vector3<f64>, radius: f64, far: f64, margin: f64) -> bool {
        let p = self.pose.transform(center);
        if p.z + radius <= 0.0 || p.z - radius > far {
            return false;
        }
        let k = &self.intrinsics;
        let (w, h) = (k.width as f64, k.height as f64);
        // Half-spaces through the camera centre: x >= left*z, x <= right*z, and the same for y.
        let left = (-margin * w - k.cx) / k.fx;
        let right = ((1.0 + margin) * w - k.cx) / k.fx;
        let top = (-margin * h - k.cy) / k.fy;
        let bottom = ((1.0 + margin) * h - k.cy) / k.fy;
        let inside = |distance: f64, slope: f64| distance / (1.0 + slope * slope).sqrt() >= -radius;
        inside(p.x - left * p.z, left)
            && inside(right * p.z - p.x, right)
            && inside(p.y - top * p.z, top)
            && inside(bottom * p.z - p.y, bottom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera() -> Camera {
        Camera {
            pose: Pose::identity(),
            intrinsics: Intrinsics { fx: 100.0, fy: 100.0, cx: 50.0, cy: 40.0, width: 100, height: 80 },
        }
    }

    #[test]
    fn projection_round_trip() {
        let k = camera().intrinsics;
        let p = k.backproject(12.0, 33.0, 2.5);
        assert!((k.project(&p) - Vector2::new(12.0, 33.0)).norm() < 1e-12);
    }

    #[test]
    fn sphere_culling() {
        let c = camera();
        assert!(c.sees_sphere(&Vector3::new(0.0, 0.0, 2.0), 0.1, 10.0, 0.0));
        assert!(!c.sees_sphere(&Vector3::new(0.0, 0.0, -2.0), 0.1, 10.0, 0.0));
        assert!(!c.sees_sphere(&Vector3::new(0.0, 0.0, 20.0), 0.1, 10.0, 0.0));
        // The right image border at z = 2 is x = 1.
        assert!(!c.sees_sphere(&Vector3::new(1.3, 0.0, 2.0), 0.1, 10.0, 0.0));
        assert!(c.sees_sphere(&Vector3::new(1.3, 0.0, 2.0), 0.4, 10.0, 0.0));
        assert!(c.sees_sphere(&Vector3::new(1.3, 0.0, 2.0), 0.1, 10.0, 0.25));
    }
}
