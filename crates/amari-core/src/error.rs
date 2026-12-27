use crate::{GaussianId, ViewId};

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    #[error("{what}: expected length {expected}, got {actual}")]
    Shape { what: &'static str, expected: usize, actual: usize },
    #[error("invalid {what}: {reason}")]
    Invalid { what: &'static str, reason: String },
    #[error("map version {given} does not follow {current}")]
    StaleVersion { given: u64, current: u64 },
    #[error("Gaussian {0:?} is not in the active map")]
    UnknownGaussian(GaussianId),
    #[error("Gaussian {0:?} is already in the map")]
    DuplicateGaussian(GaussianId),
    #[error("view {0:?} has not been observed")]
    UnknownView(ViewId),
    #[error("{0}")]
    Sequence(&'static str),
}

pub fn check_len(what: &'static str, expected: usize, actual: usize) -> Result<()> {
    if expected == actual {
        Ok(())
    } else {
        Err(Error::Shape { what, expected, actual })
    }
}
