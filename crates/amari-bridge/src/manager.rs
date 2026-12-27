use std::fs::File;
use std::io::{BufWriter, Write};

use amari_core::{Camera, Gaussian, GaussianId, Intrinsics, Pose, ViewId, ViewInformation};
use amari_policy::session::{write_record, Record, FORMAT};
use amari_policy::{Decision, PolicyConfig};
use nalgebra::{Matrix3, Vector3};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::arrays::{ids, read, rows, write, write_ids};
use crate::error;

/// Inputs of the update in progress, kept only while recording.
#[derive(Default)]
struct Inputs {
    version: u64,
    ids: Vec<GaussianId>,
    positions: Vec<[f32; 3]>,
    opacities: Vec<f32>,
    window: Vec<ViewId>,
    views: Vec<ViewInformation>,
    parameters: Vec<Gaussian>,
    decision: Decision,
}

/// Decides which Gaussians the map keeps. See `docs/integration.md` for the update sequence.
#[pyclass(unsendable)]
pub struct MemoryManager {
    inner: amari_policy::MemoryManager,
    recorder: Option<BufWriter<File>>,
    inputs: Inputs,
}

#[pymethods]
impl MemoryManager {
    /// `config` is a JSON object with the fields of `PolicyConfig`; missing fields take their default
    /// and unknown ones are errors. `record` writes a session file that `amari-bench replay` accepts.
    #[new]
    #[pyo3(signature = (config, record = None))]
    fn new(config: &str, record: Option<&str>) -> PyResult<Self> {
        let config: PolicyConfig = serde_json::from_str(config).map_err(error)?;
        let recorder = match record {
            Some(path) => {
                let mut out = BufWriter::new(File::create(path)?);
                write_record(&mut out, &Record::Header { format: FORMAT, config: config.clone() })?;
                Some(out)
            }
            None => None,
        };
        let inner = amari_policy::MemoryManager::new(config).map_err(error)?;
        Ok(Self { inner, recorder, inputs: Inputs::default() })
    }

    /// The complete configuration, defaults included.
    fn config(&self) -> PyResult<String> {
        serde_json::to_string(self.inner.config()).map_err(error)
    }

    fn begin(
        &mut self,
        version: u64,
        gaussian_ids: PyReadonlyArray1<i64>,
        positions: PyReadonlyArray2<f32>,
        opacities: PyReadonlyArray1<f32>,
        window: Vec<i64>,
    ) -> PyResult<()> {
        let inputs = Inputs {
            version,
            ids: ids(&gaussian_ids)?,
            positions: rows::<3>(&positions)?,
            opacities: opacities.as_slice()?.to_vec(),
            window: window.into_iter().map(ViewId).collect(),
            ..Default::default()
        };
        self.inner.begin(version, &inputs.ids, &inputs.positions, &inputs.opacities, &inputs.window).map_err(error)?;
        self.inputs = inputs;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn observe(
        &mut self,
        view: i64,
        world_to_camera: PyReadonlyArray2<f64>,
        intrinsics: (f64, f64, f64, f64),
        size: (usize, usize),
        median_depth: f64,
        pixels: f64,
        residual: f64,
        total: PyReadonlyArray1<f32>,
        gaussian_ids: PyReadonlyArray1<i64>,
        attribution: PyReadonlyArray2<f32>,
        visual: PyReadonlyArray1<f32>,
        residual_mass: PyReadonlyArray1<f32>,
    ) -> PyResult<()> {
        let m = world_to_camera.as_array();
        if m.dim() != (4, 4) {
            return Err(error("world_to_camera must be 4x4"));
        }
        let (fx, fy, cx, cy) = intrinsics;
        let info = ViewInformation {
            view: ViewId(view),
            camera: Camera {
                pose: Pose {
                    rotation: Matrix3::from_fn(|i, j| m[(i, j)]),
                    translation: Vector3::from_fn(|i, _| m[(i, 3)]),
                },
                intrinsics: Intrinsics { fx, fy, cx, cy, width: size.1, height: size.0 },
            },
            median_depth,
            pixels,
            residual,
            total: total.as_slice()?.to_vec(),
            ids: ids(&gaussian_ids)?,
            attribution: attribution.as_slice()?.to_vec(),
            visual: visual.as_slice()?.to_vec(),
            error: residual_mass.as_slice()?.to_vec(),
        };
        self.inner.observe(&info).map_err(error)?;
        if self.recorder.is_some() {
            self.inputs.views.push(info);
        }
        Ok(())
    }

    /// Identities of the Gaussians whose parameters `decide` needs.
    fn plan<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let needed = self.inner.plan().map_err(error)?;
        Ok(write_ids(py, needed.into_iter()))
    }

    /// Returns a dict: `version`, `remove`, `insert`, `refine`, the reasons `evict` and `archive`,
    /// `merged` as (parent, children) pairs, and `report` as JSON.
    fn decide<'py>(&mut self, py: Python<'py>, parameters: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
        let parameters = read(parameters)?;
        if self.recorder.is_some() {
            self.inputs.parameters.clone_from(&parameters);
        }
        let decision = self.inner.decide(parameters).map_err(error)?;
        let out = PyDict::new(py);
        out.set_item("version", decision.version)?;
        out.set_item("remove", write_ids(py, decision.removed()))?;
        out.set_item("insert", write(py, &decision.inserted().collect::<Vec<_>>())?)?;
        out.set_item("refine", write_ids(py, decision.refine.iter().copied()))?;
        out.set_item("evict", write_ids(py, decision.evict.iter().copied()))?;
        out.set_item("archive", write_ids(py, decision.archive.iter().copied()))?;
        out.set_item("retrieve", write_ids(py, decision.retrieve.iter().map(|g| g.id)))?;
        let merged: Vec<(u64, Vec<u64>)> =
            decision.consolidate.iter().map(|m| (m.parent.id.0, m.children.iter().map(|c| c.0).collect())).collect();
        out.set_item("merged", merged)?;
        out.set_item("report", serde_json::to_string(&decision.report).map_err(error)?)?;
        if self.recorder.is_some() {
            self.inputs.decision.clone_from(decision);
        }
        Ok(out)
    }

    fn commit(&mut self, version: u64) -> PyResult<()> {
        self.inner.commit(version).map_err(error)?;
        if let Some(out) = &mut self.recorder {
            let i = std::mem::take(&mut self.inputs);
            let record = Record::Update {
                version: i.version,
                ids: i.ids,
                positions: i.positions,
                opacities: i.opacities,
                window: i.window,
                views: i.views,
                parameters: i.parameters,
                committed: version,
                decision: Box::new(i.decision),
            };
            write_record(out, &record)?;
            out.flush()?;
        }
        Ok(())
    }

    fn abort(&mut self) {
        self.inner.abort();
    }

    /// Parameters of all historical Gaussians, for evaluation and export.
    fn historical<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        write(py, &self.inner.store().historical().collect::<Vec<_>>())
    }

    #[getter]
    fn archived(&self) -> usize {
        self.inner.store().archived()
    }

    #[getter]
    fn archive_bytes(&self) -> usize {
        self.inner.store().archive_bytes()
    }
}
