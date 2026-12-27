//! Fisher information of the camera pose under MonoGS's tracking residual.
//!
//! The derivations are in `docs/mathematical_model.md`.

pub mod attribution;
pub mod information;
pub mod jacobian;
pub mod noise;
pub mod observability;

pub use attribution::{retained_information, GroupedPixels};
pub use information::{marginal_pose, pixel_information, Frame, PixelInformation};
pub use noise::{correlation_factor, laplace_scale, NoiseModel};
pub use observability::{Direction, Info6, Observability, PosePrior, Whitener};
