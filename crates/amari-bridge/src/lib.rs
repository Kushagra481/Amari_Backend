//! Python module `amari`.
//!
//! Arrays cross the boundary as NumPy buffers, configuration and reports as JSON. The caller sends
//! identities and positions once per update and full parameters only for the Gaussians `plan` names.

mod arrays;
mod manager;

use amari_core::Intrinsics;
use amari_fim::information::{marginal_pose, pixel_information as compute, Frame};
use amari_fim::observability::normalize;
use amari_fim::{Observability, PosePrior};
use numpy::{IntoPyArray, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

pub(crate) fn error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Per-pixel pose and exposure information of a tracked frame.
///
/// All images are flat C-ordered float32 arrays; colour is planar. Returns a dict with `planes`
/// (36 x H x W), the packed `total`, the noise estimate and the observability of the pose.
#[pyfunction]
#[pyo3(signature = (size, intrinsics, color, depth, opacity, target, target_depth, mask, exposure))]
#[allow(clippy::too_many_arguments)]
fn pixel_information<'py>(
    py: Python<'py>,
    size: (usize, usize),
    intrinsics: (f64, f64, f64, f64),
    color: PyReadonlyArray1<'py, f32>,
    depth: PyReadonlyArray1<'py, f32>,
    opacity: PyReadonlyArray1<'py, f32>,
    target: PyReadonlyArray1<'py, f32>,
    target_depth: Option<PyReadonlyArray1<'py, f32>>,
    mask: PyReadonlyArray1<'py, bool>,
    exposure: (f64, f64),
) -> PyResult<Bound<'py, PyDict>> {
    let (height, width) = size;
    let (fx, fy, cx, cy) = intrinsics;
    let frame = Frame {
        intrinsics: Intrinsics { fx, fy, cx, cy, width, height },
        color: color.as_slice()?,
        depth: depth.as_slice()?,
        opacity: opacity.as_slice()?,
        target: target.as_slice()?,
        target_depth: match &target_depth {
            Some(d) => d.as_slice()?,
            None => &[],
        },
        mask: mask.as_slice()?,
        exposure: [exposure.0, exposure.1],
    };
    let info = py.detach(|| compute(&frame)).map_err(error)?;
    let pose = marginal_pose(&info.total).ok_or_else(|| error("exposure information is indefinite"))?;
    let normalized = normalize(&pose, info.median_depth);
    let observability = Observability::new(&normalized, &PosePrior::default());
    let out = PyDict::new(py);
    out.set_item("planes", info.planes.into_pyarray(py).reshape([amari_core::PACKED, height, width])?)?;
    out.set_item("total", amari_core::pack(&info.total).to_vec().into_pyarray(py))?;
    out.set_item("pose_information", pose.iter().copied().collect::<Vec<_>>().into_pyarray(py).reshape([6, 6])?)?;
    out.set_item("residual", info.residual.into_pyarray(py).reshape([height, width])?)?;
    out.set_item("median_depth", info.median_depth)?;
    out.set_item("pixels", info.pixels)?;
    out.set_item("noise", (info.noise.photometric, info.noise.depth, info.noise.correlation))?;
    out.set_item("observability", serde_json::to_string(&observability).map_err(error)?)?;
    Ok(out)
}

#[pymodule]
fn amari(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pixel_information, m)?)?;
    m.add_class::<manager::MemoryManager>()?;
    m.add("PACKED", amari_core::PACKED)?;
    m.add("FIRST_OWN_ID", amari_policy::manager::FIRST_OWN_ID)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))
}
