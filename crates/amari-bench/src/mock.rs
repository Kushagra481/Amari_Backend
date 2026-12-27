//! Stands in for MonoGS: owns the active map, applies decisions and re-measures.

use std::collections::{BTreeMap, HashSet};

use amari_core::{Camera, Error, Gaussian, GaussianId, Result, ViewId};
use amari_policy::{Decision, MemoryManager};

use crate::world::{Measurement, World};

#[derive(Debug, Clone, Default)]
pub struct MockMap {
    /// Active Gaussians with the texture each one renders.
    pub active: BTreeMap<GaussianId, (Gaussian, f64)>,
    texture: BTreeMap<GaussianId, f64>,
    pub version: u64,
}

impl MockMap {
    pub fn insert(&mut self, gaussian: Gaussian, texture: f64) {
        self.texture.insert(gaussian.id, texture);
        self.active.insert(gaussian.id, (gaussian, texture));
    }

    pub fn snapshot(&self) -> Vec<(Gaussian, f64)> {
        self.active.values().cloned().collect()
    }

    /// Applies a decision the way the MonoGS adapter must: all of it or nothing.
    pub fn apply(&mut self, decision: &Decision) -> Result<()> {
        if decision.version != self.version {
            return Err(Error::StaleVersion { given: decision.version, current: self.version });
        }
        let removed: HashSet<GaussianId> = decision.removed().collect();
        if let Some(&id) = removed.iter().find(|id| !self.active.contains_key(id)) {
            return Err(Error::UnknownGaussian(id));
        }
        if let Some(g) = decision.inserted().find(|g| self.active.contains_key(&g.id)) {
            return Err(Error::DuplicateGaussian(g.id));
        }
        for m in &decision.consolidate {
            let mean = m.children.iter().map(|c| self.texture[c]).sum::<f64>() / m.children.len() as f64;
            self.texture.insert(m.parent.id, mean);
        }
        for id in &removed {
            self.active.remove(id);
        }
        for g in decision.inserted() {
            self.active.insert(g.id, (g.clone(), self.texture[&g.id]));
        }
        self.version += 1;
        Ok(())
    }

    /// Runs one complete update for the newest camera.
    pub fn step(
        &mut self,
        manager: &mut MemoryManager,
        world: &World,
        view: ViewId,
        camera: &Camera,
        window: &[ViewId],
    ) -> Result<(Decision, Measurement)> {
        let map = self.snapshot();
        let ids: Vec<_> = map.iter().map(|(g, _)| g.id).collect();
        let positions: Vec<_> = map.iter().map(|(g, _)| g.position).collect();
        let opacities: Vec<_> = map.iter().map(|(g, _)| g.opacity).collect();
        let measurement = world.measure(view, camera, &map);
        manager.begin(self.version, &ids, &positions, &opacities, window)?;
        manager.observe(&measurement.info)?;
        let needed = manager.plan()?;
        let parameters = needed.iter().map(|id| self.active[id].0.clone()).collect();
        let decision = manager.decide(parameters)?.clone();
        self.apply(&decision)?;
        manager.commit(self.version)?;
        Ok((decision, measurement))
    }
}
