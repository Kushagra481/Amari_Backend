//! Gaussian parameters as a dict of arrays, one row per Gaussian.

use amari_core::{error::check_len, Gaussian, GaussianId};
use numpy::{IntoPyArray, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::error;

pub fn ids(values: &PyReadonlyArray1<i64>) -> PyResult<Vec<GaussianId>> {
    values
        .as_slice()?
        .iter()
        .map(|&v| u64::try_from(v).map(GaussianId).map_err(|_| error(format!("negative Gaussian id {v}"))))
        .collect()
}

pub fn rows<const N: usize>(values: &PyReadonlyArray2<f32>) -> PyResult<Vec<[f32; N]>> {
    if values.shape()[1] != N {
        return Err(error(format!("expected {N} columns, got {}", values.shape()[1])));
    }
    Ok(values.as_slice()?.as_chunks::<N>().0.to_vec())
}

pub fn read(dict: &Bound<PyDict>) -> PyResult<Vec<Gaussian>> {
    let get = |key: &str| dict.get_item(key)?.ok_or_else(|| error(format!("missing Gaussian parameter `{key}`")));
    let ids = ids(&get("ids")?.extract()?)?;
    let position = rows::<3>(&get("position")?.extract()?)?;
    let scale = rows::<3>(&get("scale")?.extract()?)?;
    let rotation = rows::<4>(&get("rotation")?.extract()?)?;
    let opacity: PyReadonlyArray1<f32> = get("opacity")?.extract()?;
    let appearance: PyReadonlyArray2<f32> = get("appearance")?.extract()?;
    let keyframe: PyReadonlyArray1<i32> = get("keyframe")?.extract()?;
    let (opacity, keyframe) = (opacity.as_slice()?, keyframe.as_slice()?);
    let width = appearance.shape()[1];
    let appearance = appearance.as_slice()?;
    let n = ids.len();
    for (what, length) in [
        ("position", position.len()),
        ("scale", scale.len()),
        ("rotation", rotation.len()),
        ("opacity", opacity.len()),
        ("keyframe", keyframe.len()),
    ] {
        check_len(what, n, length).map_err(error)?;
    }
    check_len("appearance", n * width, appearance.len()).map_err(error)?;
    Ok((0..n)
        .map(|i| Gaussian {
            id: ids[i],
            position: position[i],
            scale: scale[i],
            rotation: rotation[i],
            opacity: opacity[i],
            appearance: appearance[i * width..(i + 1) * width].to_vec(),
            keyframe: keyframe[i],
        })
        .collect())
}

pub fn write_ids<'py>(py: Python<'py>, ids: impl Iterator<Item = GaussianId>) -> Bound<'py, PyAny> {
    ids.map(|id| id.0 as i64).collect::<Vec<_>>().into_pyarray(py).into_any()
}

pub fn write<'py>(py: Python<'py>, gaussians: &[&Gaussian]) -> PyResult<Bound<'py, PyDict>> {
    let n = gaussians.len();
    let width = gaussians.first().map_or(0, |g| g.appearance.len());
    let table = |columns: usize, row: &dyn Fn(&Gaussian) -> &[f32]| {
        let flat: Vec<f32> = gaussians.iter().flat_map(|g| row(g).iter().copied()).collect();
        flat.into_pyarray(py).reshape([n, columns])
    };
    let out = PyDict::new(py);
    out.set_item("ids", write_ids(py, gaussians.iter().map(|g| g.id)))?;
    out.set_item("position", table(3, &|g| &g.position)?)?;
    out.set_item("scale", table(3, &|g| &g.scale)?)?;
    out.set_item("rotation", table(4, &|g| &g.rotation)?)?;
    out.set_item("appearance", table(width, &|g| &g.appearance)?)?;
    out.set_item("opacity", gaussians.iter().map(|g| g.opacity).collect::<Vec<_>>().into_pyarray(py))?;
    out.set_item("keyframe", gaussians.iter().map(|g| g.keyframe).collect::<Vec<_>>().into_pyarray(py))?;
    Ok(out)
}
