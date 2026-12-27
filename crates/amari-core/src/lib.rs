//! Types shared by the Amari crates.
//!
//! Conventions follow MonoGS: poses map world to camera, the camera looks along +z, pixel (0, 0) is the
//! centre of the top-left pixel, and quaternions are stored as (w, x, y, z).

pub mod camera;
pub mod error;
pub mod gaussian;
pub mod observations;
pub mod pose;
pub mod rng;

pub use camera::{Camera, Intrinsics};
pub use error::{Error, Result};
pub use gaussian::{Gaussian, GaussianId};
pub use observations::{pack, unpack, Info8, ViewId, ViewInformation, PACKED};
pub use pose::Pose;
