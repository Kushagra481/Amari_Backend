//! A room whose Gaussians have independent visual size and information content.
//!
//! Rendered size and pose information are correlated in real maps, which would hide whether a policy
//! tells them apart. Here large blank wall patches cover most pixels, while small textured objects carry
//! most of the gradient.

use amari_core::{
    pack, rng::SplitMix64, Camera, Gaussian, GaussianId, Info8, Intrinsics, Pose, ViewId, ViewInformation,
};
use amari_fim::jacobian::{flow_jacobian, photometric_row};
use amari_fim::GroupedPixels;
use nalgebra::{Matrix3, RowVector2, SVector, Vector3};

pub const INTRINSICS: Intrinsics = Intrinsics { fx: 260.0, fy: 260.0, cx: 160.0, cy: 120.0, width: 320, height: 240 };

#[derive(Debug, Clone)]
pub struct Surfel {
    pub gaussian: Gaussian,
    /// Image gradient it produces, in intensity per pixel.
    pub texture: f64,
}

#[derive(Debug, Clone, Default)]
pub struct World {
    pub surfels: Vec<Surfel>,
}

/// Exact measurement of one view: what the MonoGS adapter obtains by differentiating the rasterizer.
#[derive(Debug, Clone)]
pub struct Measurement {
    pub info: ViewInformation,
    pub pixels: GroupedPixels,
}

impl World {
    /// Walls of a `size` x `size` room (y is down, 2.4 m high) and clusters of small textured objects.
    pub fn room(seed: u64, walls: usize, details: usize, size: f32) -> Self {
        let mut rng = SplitMix64::new(seed);
        let mut world = Self::default();
        let half = size as f64 / 2.0;
        for _ in 0..walls {
            let (along, height) = (rng.uniform(-half, half), rng.uniform(-1.2, 1.2));
            let position = match rng.next_u64() % 4 {
                0 => [along, height, half],
                1 => [along, height, -half],
                2 => [half, height, along],
                _ => [-half, height, along],
            };
            let texture = rng.uniform(0.0, 0.004);
            world.add(position, 0.12, texture, 0.5 + rng.uniform(-0.02, 0.02));
        }
        let clusters: Vec<[f64; 3]> = (0..details.div_ceil(40))
            .map(|_| {
                let bearing = rng.uniform(0.0, std::f64::consts::TAU);
                let radius = rng.uniform(0.55, 0.9) * half;
                [radius * bearing.cos(), rng.uniform(-0.6, 0.9), radius * bearing.sin()]
            })
            .collect();
        for i in 0..details {
            let c = clusters[i % clusters.len()];
            let position = c.map(|v| v + 0.12 * rng.normal());
            let (texture, shade) = (rng.uniform(0.05, 0.25), rng.uniform(0.0, 1.0));
            world.add(position, 0.012, texture, shade);
        }
        world
    }

    pub fn add(&mut self, position: [f64; 3], scale: f32, texture: f64, shade: f64) -> GaussianId {
        let id = GaussianId(self.surfels.len() as u64);
        self.surfels.push(Surfel {
            gaussian: Gaussian {
                id,
                position: position.map(|v| v as f32),
                scale: [scale; 3],
                rotation: [1.0, 0.0, 0.0, 0.0],
                opacity: 0.9,
                appearance: vec![((shade - 0.5) / 0.282_094_8) as f32; 3],
                keyframe: 0,
            },
            texture,
        });
        id
    }

    /// A camera at `position` whose optical axis has the given bearing in the horizontal plane.
    pub fn camera(position: [f64; 3], bearing: f64) -> Camera {
        let forward = Vector3::new(bearing.sin(), 0.0, bearing.cos());
        let down = Vector3::y();
        let right = down.cross(&forward);
        let rotation = Matrix3::from_rows(&[right.transpose(), down.transpose(), forward.transpose()]);
        Camera { pose: Pose { rotation, translation: -(rotation * Vector3::from(position)) }, intrinsics: INTRINSICS }
    }

    /// Splats `map` into a coarse depth-ordered image and records blending weights per sample.
    pub fn measure(&self, view: ViewId, camera: &Camera, map: &[(Gaussian, f64)]) -> Measurement {
        const STRIDE: usize = 4;
        let k = camera.intrinsics;
        let (w, h) = (k.width / STRIDE, k.height / STRIDE);
        let mut layers: Vec<Vec<(f64, usize, f64)>> = vec![Vec::new(); w * h];
        for (i, (g, _)) in map.iter().enumerate() {
            let p = camera.pose.transform(&g.mean());
            if p.z < 0.1 {
                continue;
            }
            let center = k.project(&p);
            let sigma = (k.fx * g.scale[0] as f64 / p.z).max(0.7);
            let reach = 2.5 * sigma;
            let cell = |v: f64, n: usize| (v / STRIDE as f64).clamp(0.0, n as f64) as usize;
            for y in cell(center.y - reach, h)..cell(center.y + reach + STRIDE as f64, h) {
                for x in cell(center.x - reach, w)..cell(center.x + reach + STRIDE as f64, w) {
                    let (dx, dy) = ((x * STRIDE) as f64 - center.x, (y * STRIDE) as f64 - center.y);
                    let alpha = g.opacity as f64 * (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp();
                    if alpha > 1.0 / 255.0 {
                        layers[y * w + x].push((p.z, i, alpha));
                    }
                }
            }
        }
        let mut pixels = GroupedPixels::default();
        let mut visual = vec![0.0f32; map.len()];
        let mut depths = Vec::new();
        for (index, layer) in layers.iter_mut().enumerate() {
            layer.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let mut transmittance = 1.0;
            let mut weights = Vec::with_capacity(layer.len());
            for &(_, i, alpha) in layer.iter() {
                weights.push((i, alpha * transmittance));
                transmittance *= 1.0 - alpha;
            }
            let opacity: f64 = weights.iter().map(|(_, w)| w).sum();
            if opacity < 0.5 {
                continue;
            }
            let depth = layer.iter().zip(&weights).map(|(l, w)| l.0 * w.1).sum::<f64>() / opacity;
            let texture = weights.iter().map(|&(i, w)| map[i].1 * w).sum::<f64>() / opacity;
            // A fixed pseudo-random gradient orientation per sample.
            let angle = SplitMix64::new(index as u64).uniform(0.0, std::f64::consts::TAU);
            let gradient = RowVector2::new(texture * angle.cos(), texture * angle.sin());
            let (u, v) = (((index % w) * STRIDE) as f64, ((index / w) * STRIDE) as f64);
            let flow = flow_jacobian(&k, &k.backproject(u, v, depth));
            let mut j = SVector::<f64, 8>::zeros();
            j.fixed_rows_mut::<6>(0).copy_from(&photometric_row(&gradient, &flow).transpose());
            j[6] = 0.5;
            j[7] = 1.0;
            const NOISE: f64 = 0.03;
            weights.iter_mut().for_each(|(i, w)| {
                visual[*i] += *w as f32;
                *w /= opacity;
            });
            pixels.information.push(j * j.transpose() / (NOISE * NOISE));
            pixels.weights.push(weights);
            depths.push(depth);
        }
        depths.sort_by(f64::total_cmp);
        let attribution = pixels.attribution(map.len());
        let seen: Vec<usize> = (0..map.len()).filter(|&i| visual[i] > 0.0).collect();
        let info = ViewInformation {
            view,
            camera: *camera,
            median_depth: depths.get(depths.len() / 2).copied().unwrap_or(1.0),
            pixels: (depths.len() as f64).max(1.0),
            residual: 0.02,
            total: pack(&pixels.total()).to_vec(),
            ids: seen.iter().map(|&i| map[i].0.id).collect(),
            attribution: seen.iter().flat_map(|&i| pack(&attribution[i])).collect(),
            visual: seen.iter().map(|&i| visual[i]).collect(),
            error: seen.iter().map(|&i| visual[i] * 0.02).collect(),
        };
        Measurement { info, pixels }
    }
}

/// Information of a reduced map under the exact quadratic removal model.
pub fn exact_without(measurement: &Measurement, gone: &dyn Fn(usize) -> bool) -> Info8 {
    measurement.pixels.without(gone)
}
