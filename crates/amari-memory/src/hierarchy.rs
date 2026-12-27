//! A sparse voxel pyramid over active and archived Gaussians.
//!
//! Cells are hashed by level and integer coordinates; a cell's edge is `leaf_size * 2^level`. Leaves list
//! their Gaussians, upper levels aggregate counts so that culling can skip empty or irrelevant space.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use amari_core::{Camera, Error, Gaussian, GaussianId, Result};
use nalgebra::Vector3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HierarchyConfig {
    /// Edge of the finest cell in metres.
    pub leaf_size: f64,
    /// Number of levels including the leaves.
    pub levels: u8,
}

impl Default for HierarchyConfig {
    fn default() -> Self {
        Self { leaf_size: 0.1, levels: 5 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NodeKey {
    pub level: u8,
    pub cell: [i32; 3],
}

impl NodeKey {
    pub fn parent(&self) -> Self {
        // The arithmetic shift floors, which keeps negative cells under the right parent.
        Self { level: self.level + 1, cell: self.cell.map(|c| c >> 1) }
    }
}

/// Where a Gaussian's authoritative parameters are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum State {
    /// In MonoGS, as MonoGS created it.
    Active,
    /// In MonoGS, standing in for archived originals.
    Consolidated,
    /// In Amari's archive, waiting for a revisit.
    Historical,
    /// In Amari's archive as the fine version of an active consolidated Gaussian.
    Replaced,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Archived {
    pub gaussian: Gaussian,
    /// The consolidated Gaussian that replaced it, if any.
    pub parent: Option<GaussianId>,
    /// Update at which it left the active map.
    pub since: u64,
}

#[derive(Debug, Clone, Default)]
struct Node {
    active: usize,
    historical: usize,
    children: BTreeSet<NodeKey>,
    /// Leaves only.
    members: BTreeSet<GaussianId>,
    stored: BTreeSet<GaussianId>,
    last_seen: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeSummary {
    pub key: NodeKey,
    pub active: usize,
    pub historical: usize,
    pub last_seen: u64,
}

#[derive(Debug, Clone, Copy)]
struct Live {
    leaf: NodeKey,
    position: [f32; 3],
}

/// Difference between two consecutive snapshots of the active map.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Change {
    pub inserted: Vec<GaussianId>,
    pub removed: Vec<GaussianId>,
    pub moved: usize,
}

#[derive(Debug, Clone)]
pub struct Hierarchy {
    config: HierarchyConfig,
    nodes: BTreeMap<NodeKey, Node>,
    roots: BTreeSet<NodeKey>,
    live: HashMap<GaussianId, Live>,
    archive: BTreeMap<GaussianId, Archived>,
    children: HashMap<GaussianId, Vec<GaussianId>>,
    archive_bytes: usize,
    discarded: u64,
}

impl Hierarchy {
    pub fn new(config: HierarchyConfig) -> Result<Self> {
        if !(config.leaf_size.is_finite() && config.leaf_size > 0.0) || !(1..=16).contains(&config.levels) {
            return Err(Error::Invalid { what: "hierarchy", reason: format!("{config:?}") });
        }
        Ok(Self {
            config,
            nodes: BTreeMap::new(),
            roots: BTreeSet::new(),
            live: HashMap::new(),
            archive: BTreeMap::new(),
            children: HashMap::new(),
            archive_bytes: 0,
            discarded: 0,
        })
    }

    pub fn active(&self) -> usize {
        self.live.len()
    }

    pub fn archived(&self) -> usize {
        self.archive.len()
    }

    /// Parameter bytes held by the archive.
    pub fn archive_bytes(&self) -> usize {
        self.archive_bytes
    }

    /// Gaussians whose parameters exist nowhere any more because Amari dropped them.
    pub fn discarded(&self) -> u64 {
        self.discarded
    }

    pub fn state(&self, id: GaussianId) -> Option<State> {
        if self.live.contains_key(&id) {
            return Some(if self.children.contains_key(&id) { State::Consolidated } else { State::Active });
        }
        self.archive.get(&id).map(|a| if a.parent.is_some() { State::Replaced } else { State::Historical })
    }

    pub fn leaf(&self, id: GaussianId) -> Option<NodeKey> {
        self.live.get(&id).map(|l| l.leaf)
    }

    pub fn position(&self, id: GaussianId) -> Option<[f32; 3]> {
        self.live.get(&id).map(|l| l.position)
    }

    pub fn ids(&self) -> impl Iterator<Item = GaussianId> + '_ {
        self.live.keys().copied()
    }

    pub fn members(&self, key: NodeKey) -> Vec<GaussianId> {
        self.nodes.get(&key).map(|n| n.members.iter().copied().collect()).unwrap_or_default()
    }

    /// Originals behind a consolidated Gaussian.
    pub fn originals(&self, id: GaussianId) -> &[GaussianId] {
        self.children.get(&id).map(Vec::as_slice).unwrap_or(&[])
    }

    pub fn level(&self, level: u8) -> impl Iterator<Item = NodeSummary> + '_ {
        self.nodes.iter().filter(move |(k, _)| k.level == level).map(|(&key, n)| NodeSummary {
            key,
            active: n.active,
            historical: n.historical,
            last_seen: n.last_seen,
        })
    }

    pub fn bounds(&self, key: NodeKey) -> (Vector3<f64>, f64) {
        let edge = self.config.leaf_size * f64::from(1u32 << key.level);
        let center = Vector3::from_fn(|i, _| (f64::from(key.cell[i]) + 0.5) * edge);
        (center, edge * 0.5 * 3f64.sqrt())
    }

    fn leaf_key(&self, position: &[f32; 3]) -> Result<NodeKey> {
        let mut cell = [0; 3];
        for i in 0..3 {
            let c = (position[i] as f64 / self.config.leaf_size).floor();
            if !c.is_finite() || c.abs() > f64::from(i32::MAX / 2) {
                return Err(Error::Invalid { what: "position", reason: format!("{position:?}") });
            }
            cell[i] = c as i32;
        }
        Ok(NodeKey { level: 0, cell })
    }

    fn adjust(&mut self, leaf: NodeKey, active: isize, historical: isize) {
        let mut key = leaf;
        let mut child: Option<(NodeKey, bool)> = None;
        loop {
            let node = self.nodes.entry(key).or_default();
            node.active = node.active.checked_add_signed(active).expect("active count underflow");
            node.historical = node.historical.checked_add_signed(historical).expect("archive count underflow");
            if let Some((c, empty)) = child {
                if empty {
                    node.children.remove(&c);
                } else {
                    node.children.insert(c);
                }
            }
            let empty = node.active == 0 && node.historical == 0;
            if empty {
                self.nodes.remove(&key);
            }
            if key.level + 1 == self.config.levels {
                if empty {
                    self.roots.remove(&key);
                } else {
                    self.roots.insert(key);
                }
                return;
            }
            child = Some((key, empty));
            key = key.parent();
        }
    }

    fn insert_live(&mut self, id: GaussianId, position: [f32; 3]) -> Result<()> {
        let leaf = self.leaf_key(&position)?;
        self.adjust(leaf, 1, 0);
        self.nodes.get_mut(&leaf).expect("leaf exists").members.insert(id);
        self.live.insert(id, Live { leaf, position });
        Ok(())
    }

    fn remove_live(&mut self, id: GaussianId) -> Result<Live> {
        let live = self.live.remove(&id).ok_or(Error::UnknownGaussian(id))?;
        if let Some(node) = self.nodes.get_mut(&live.leaf) {
            node.members.remove(&id);
        }
        self.adjust(live.leaf, -1, 0);
        Ok(live)
    }

    /// Drops the archived originals of a consolidated Gaussian, recursively.
    fn drop_originals(&mut self, id: GaussianId) {
        for child in self.children.remove(&id).unwrap_or_default() {
            if let Some(a) = self.archive.remove(&child) {
                self.archive_bytes -= a.gaussian.parameter_bytes();
                self.discarded += 1;
            }
            self.drop_originals(child);
        }
    }

    /// Brings the index in line with MonoGS's active map. Nothing changes if an error is returned.
    pub fn sync(&mut self, ids: &[GaussianId], positions: &[[f32; 3]]) -> Result<Change> {
        amari_core::error::check_len("positions", ids.len(), positions.len())?;
        let mut present = HashSet::with_capacity(ids.len());
        for (&id, position) in ids.iter().zip(positions) {
            if !present.insert(id) {
                return Err(Error::DuplicateGaussian(id));
            }
            if self.archive.contains_key(&id) {
                return Err(Error::DuplicateGaussian(id));
            }
            self.leaf_key(position)?;
        }
        let mut removed: Vec<GaussianId> = self.live.keys().filter(|id| !present.contains(id)).copied().collect();
        removed.sort_unstable();
        let mut change = Change { removed, ..Default::default() };
        for &id in &change.removed {
            // MonoGS pruned it. A pruned stand-in takes its originals along.
            self.remove_live(id)?;
            self.drop_originals(id);
        }
        for (&id, &position) in ids.iter().zip(positions) {
            let leaf = self.leaf_key(&position)?;
            match self.live.get_mut(&id) {
                Some(live) if live.leaf == leaf => live.position = position,
                Some(_) => {
                    let seen = self.nodes[&self.live[&id].leaf].last_seen;
                    self.remove_live(id)?;
                    self.insert_live(id, position)?;
                    let node = self.nodes.get_mut(&leaf).expect("leaf exists");
                    node.last_seen = node.last_seen.max(seen);
                    change.moved += 1;
                }
                None => {
                    self.insert_live(id, position)?;
                    change.inserted.push(id);
                }
            }
        }
        Ok(change)
    }

    /// Records that a view observed these Gaussians.
    pub fn mark_seen(&mut self, ids: impl Iterator<Item = GaussianId>, update: u64) {
        for id in ids {
            if let Some(live) = self.live.get(&id) {
                let node = self.nodes.get_mut(&live.leaf).expect("live leaf exists");
                node.last_seen = node.last_seen.max(update);
            }
        }
    }

    fn store(&mut self, gaussian: Gaussian, parent: Option<GaussianId>, since: u64) -> Result<()> {
        let id = gaussian.id;
        self.archive_bytes += gaussian.parameter_bytes();
        if parent.is_none() {
            let leaf = self.leaf_key(&gaussian.position)?;
            self.adjust(leaf, 0, 1);
            self.nodes.get_mut(&leaf).expect("leaf exists").stored.insert(id);
        }
        self.archive.insert(id, Archived { gaussian, parent, since });
        Ok(())
    }

    fn unstore(&mut self, id: GaussianId) -> Result<Archived> {
        let archived = self.archive.remove(&id).ok_or(Error::UnknownGaussian(id))?;
        self.archive_bytes -= archived.gaussian.parameter_bytes();
        if archived.parent.is_none() {
            let leaf = self.leaf_key(&archived.gaussian.position)?;
            if let Some(node) = self.nodes.get_mut(&leaf) {
                node.stored.remove(&id);
            }
            self.adjust(leaf, 0, -1);
        }
        Ok(archived)
    }

    fn require_live(&self, id: GaussianId) -> Result<()> {
        if self.live.contains_key(&id) {
            Ok(())
        } else {
            Err(Error::UnknownGaussian(id))
        }
    }

    /// Moves a Gaussian's parameters from MonoGS to the archive.
    pub fn archive(&mut self, gaussian: Gaussian, update: u64) -> Result<()> {
        self.leaf_key(&gaussian.position)?;
        self.remove_live(gaussian.id)?;
        self.store(gaussian, None, update)
    }

    /// Replaces active Gaussians by one stand-in and keeps the originals.
    pub fn consolidate(&mut self, parent: &Gaussian, originals: Vec<Gaussian>, update: u64) -> Result<()> {
        if self.state(parent.id).is_some() {
            return Err(Error::DuplicateGaussian(parent.id));
        }
        self.leaf_key(&parent.position)?;
        for g in &originals {
            self.require_live(g.id)?;
        }
        let ids = originals.iter().map(|g| g.id).collect();
        for g in originals {
            self.remove_live(g.id)?;
            self.store(g, Some(parent.id), update)?;
        }
        self.insert_live(parent.id, parent.position)?;
        self.children.insert(parent.id, ids);
        Ok(())
    }

    /// Brings historical Gaussians back into the active map.
    pub fn retrieve(&mut self, id: GaussianId) -> Result<Gaussian> {
        if self.state(id) != Some(State::Historical) {
            return Err(Error::UnknownGaussian(id));
        }
        let gaussian = self.unstore(id)?.gaussian;
        self.insert_live(id, gaussian.position)?;
        Ok(gaussian)
    }

    /// Undoes a consolidation: the stand-in goes and its originals become active again.
    pub fn split(&mut self, id: GaussianId) -> Result<Vec<Gaussian>> {
        self.require_live(id)?;
        let ids = self.children.remove(&id).ok_or(Error::UnknownGaussian(id))?;
        self.remove_live(id)?;
        let mut originals = Vec::with_capacity(ids.len());
        for child in ids {
            // The archive budget may already have dropped it.
            if let Ok(archived) = self.unstore(child) {
                self.insert_live(child, archived.gaussian.position)?;
                originals.push(archived.gaussian);
            }
        }
        Ok(originals)
    }

    /// Discards an active Gaussian for good, along with any originals it stood for.
    pub fn evict(&mut self, id: GaussianId) -> Result<()> {
        self.remove_live(id)?;
        self.drop_originals(id);
        self.discarded += 1;
        Ok(())
    }

    /// Archived Gaussians that no active stand-in represents.
    pub fn historical(&self) -> impl Iterator<Item = &Gaussian> + '_ {
        self.archive.values().filter(|a| a.parent.is_none()).map(|a| &a.gaussian)
    }

    pub fn archived_gaussian(&self, id: GaussianId) -> Option<&Archived> {
        self.archive.get(&id)
    }

    /// Enforces the archive budget. This is the store's only silent loss of detail, so it goes in a fixed
    /// order: originals whose stand-in is still in the map first, then the oldest historical Gaussians.
    pub fn trim_archive(&mut self, budget_bytes: usize) -> usize {
        if self.archive_bytes <= budget_bytes {
            return 0;
        }
        let mut order: Vec<(bool, u64, GaussianId)> =
            self.archive.iter().map(|(&id, a)| (a.parent.is_none(), a.since, id)).collect();
        order.sort_unstable();
        let mut dropped = 0;
        for (_, _, id) in order {
            if self.archive_bytes <= budget_bytes {
                break;
            }
            if !self.archive.contains_key(&id) {
                continue; // went with its stand-in
            }
            let archived = self.unstore(id).expect("listed in the archive");
            if let Some(siblings) = archived.parent.and_then(|p| self.children.get_mut(&p)) {
                siblings.retain(|&s| s != id);
            }
            // A stand-in that lost all originals is an ordinary Gaussian from now on.
            if let Some(p) = archived.parent {
                if self.children.get(&p).is_some_and(Vec::is_empty) {
                    self.children.remove(&p);
                }
            }
            let before = self.archive.len();
            self.drop_originals(id);
            dropped += 1 + before - self.archive.len();
            self.discarded += 1;
        }
        dropped
    }

    /// Historical Gaussians in leaves the camera may see, nearest leaf first.
    ///
    /// Descends from the coarsest level and skips every subtree without archived content or outside the
    /// frustum, so the cost follows what is visible and not the size of the archive.
    pub fn visible_archive(&self, camera: &Camera, far: f64, margin: f64) -> Vec<(NodeKey, Vec<GaussianId>)> {
        let mut found = Vec::new();
        let mut stack: Vec<NodeKey> = self.roots.iter().copied().collect();
        while let Some(key) = stack.pop() {
            let node = &self.nodes[&key];
            if node.historical == 0 {
                continue;
            }
            let (center, radius) = self.bounds(key);
            if !camera.sees_sphere(&center, radius, far, margin) {
                continue;
            }
            if key.level == 0 {
                let distance = (center - camera.pose.center()).norm();
                found.push((distance, key, node.stored.iter().copied().collect::<Vec<_>>()));
            } else {
                stack.extend(node.children.iter().copied());
            }
        }
        found.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        found.into_iter().map(|(_, key, ids)| (key, ids)).collect()
    }

    /// Recomputes every invariant from scratch. For tests and debugging.
    pub fn validate(&self) -> std::result::Result<(), String> {
        let mut active: HashMap<NodeKey, usize> = HashMap::new();
        let mut historical: HashMap<NodeKey, usize> = HashMap::new();
        let mut climb = |leaf: NodeKey, map: usize| {
            let mut key = leaf;
            loop {
                *(if map == 0 { &mut active } else { &mut historical }).entry(key).or_default() += 1;
                if key.level + 1 == self.config.levels {
                    break;
                }
                key = key.parent();
            }
        };
        for (id, live) in &self.live {
            if self.archive.contains_key(id) {
                return Err(format!("{id:?} is both active and archived"));
            }
            if !self.nodes.get(&live.leaf).is_some_and(|n| n.members.contains(id)) {
                return Err(format!("{id:?} is missing from its leaf"));
            }
            climb(live.leaf, 0);
        }
        let mut bytes = 0;
        for (id, a) in &self.archive {
            bytes += a.gaussian.parameter_bytes();
            match a.parent {
                Some(p) => {
                    if !self.children.get(&p).is_some_and(|c| c.contains(id)) {
                        return Err(format!("{id:?} is not listed by its stand-in"));
                    }
                    if self.state(p).is_none() {
                        return Err(format!("the stand-in of {id:?} is gone"));
                    }
                }
                None => climb(self.leaf_key(&a.gaussian.position).map_err(|e| e.to_string())?, 1),
            }
        }
        if bytes != self.archive_bytes {
            return Err(format!("archive holds {bytes} bytes, counter says {}", self.archive_bytes));
        }
        for (key, node) in &self.nodes {
            let expected = (active.get(key).copied().unwrap_or(0), historical.get(key).copied().unwrap_or(0));
            if (node.active, node.historical) != expected {
                return Err(format!("{key:?} counts {:?}, expected {expected:?}", (node.active, node.historical)));
            }
        }
        if active.keys().chain(historical.keys()).any(|k| !self.nodes.contains_key(k)) {
            return Err("a populated node is missing".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consolidation::merge;
    use amari_core::{rng::SplitMix64, Intrinsics, Pose};

    fn gaussian(id: u64, position: [f32; 3]) -> Gaussian {
        Gaussian {
            id: GaussianId(id),
            position,
            scale: [0.01; 3],
            rotation: [1.0, 0.0, 0.0, 0.0],
            opacity: 0.9,
            appearance: vec![0.1, 0.2, 0.3],
            keyframe: 0,
        }
    }

    fn store() -> Hierarchy {
        Hierarchy::new(HierarchyConfig { leaf_size: 0.25, levels: 4 }).unwrap()
    }

    fn filled(n: u64, seed: u64) -> (Hierarchy, BTreeMap<GaussianId, Gaussian>) {
        let mut rng = SplitMix64::new(seed);
        let map: BTreeMap<_, _> = (0..n)
            .map(|i| {
                let p = [0; 3].map(|_: i32| rng.uniform(-3.0, 3.0) as f32);
                (GaussianId(i), gaussian(i, p))
            })
            .collect();
        let mut h = store();
        let ids: Vec<_> = map.keys().copied().collect();
        let positions: Vec<_> = map.values().map(|g| g.position).collect();
        h.sync(&ids, &positions).unwrap();
        (h, map)
    }

    #[test]
    fn negative_cells_have_the_right_parent() {
        let key = NodeKey { level: 0, cell: [-1, -2, 3] };
        assert_eq!(key.parent().cell, [-1, -1, 1]);
    }

    #[test]
    fn sync_reports_changes_and_rejects_bad_input_untouched() {
        let mut h = store();
        let (a, b) = (GaussianId(1), GaussianId(2));
        let change = h.sync(&[a, b], &[[0.0; 3], [1.0; 3]]).unwrap();
        assert_eq!(change.inserted, vec![a, b]);
        let change = h.sync(&[b], &[[2.0; 3]]).unwrap();
        assert_eq!((change.removed, change.moved), (vec![a], 1));
        assert!(h.sync(&[a, a], &[[0.0; 3]; 2]).is_err());
        assert!(h.sync(&[a], &[[f32::NAN; 3]]).is_err());
        assert_eq!(h.active(), 1);
        h.validate().unwrap();
    }

    #[test]
    fn archived_gaussians_come_back_bit_for_bit() {
        let (mut h, map) = filled(50, 1);
        let original = map[&GaussianId(7)].clone();
        h.archive(original.clone(), 1).unwrap();
        assert_eq!(h.state(GaussianId(7)), Some(State::Historical));
        assert_eq!(h.active(), 49);
        assert!(h.archive(original.clone(), 1).is_err());
        assert_eq!(h.retrieve(GaussianId(7)).unwrap(), original);
        assert_eq!(h.archive_bytes(), 0);
        h.validate().unwrap();
    }

    #[test]
    fn consolidation_is_reversible_even_when_nested() {
        let mut h = store();
        let [a, b, c] = [gaussian(1, [0.0; 3]), gaussian(2, [0.01, 0.0, 0.0]), gaussian(3, [0.02, 0.0, 0.0])];
        h.sync(&[a.id, b.id, c.id], &[a.position, b.position, c.position]).unwrap();
        let ab = merge(GaussianId(100), &a, &b);
        h.consolidate(&ab, vec![a.clone(), b.clone()], 1).unwrap();
        let abc = merge(GaussianId(101), &ab, &c);
        h.consolidate(&abc, vec![ab.clone(), c.clone()], 2).unwrap();
        assert_eq!((h.active(), h.archived()), (1, 4));
        assert_eq!(h.state(ab.id), Some(State::Replaced));
        h.validate().unwrap();
        assert_eq!(h.split(abc.id).unwrap(), vec![ab.clone(), c]);
        assert_eq!(h.split(ab.id).unwrap(), vec![a, b]);
        assert_eq!((h.active(), h.archived(), h.discarded()), (3, 0, 0));
        h.validate().unwrap();
    }

    #[test]
    fn a_pruned_stand_in_takes_its_originals_along() {
        let mut h = store();
        let (a, b) = (gaussian(1, [0.0; 3]), gaussian(2, [0.01, 0.0, 0.0]));
        h.sync(&[a.id, b.id], &[a.position, b.position]).unwrap();
        let m = merge(GaussianId(9), &a, &b);
        h.consolidate(&m, vec![a, b], 1).unwrap();
        h.sync(&[], &[]).unwrap();
        assert_eq!((h.active(), h.archived(), h.discarded()), (0, 0, 2));
        h.validate().unwrap();
    }

    #[test]
    fn visible_archive_matches_brute_force() {
        let (mut h, map) = filled(600, 2);
        for g in map.values().filter(|g| g.id.0 % 2 == 0) {
            h.archive(g.clone(), 1).unwrap();
        }
        let camera = Camera {
            pose: Pose::exp(&nalgebra::Vector6::new(0.1, -0.2, 0.5, 0.2, 0.7, 0.1)),
            intrinsics: Intrinsics { fx: 300.0, fy: 300.0, cx: 160.0, cy: 120.0, width: 320, height: 240 },
        };
        let found = h.visible_archive(&camera, 10.0, 0.0);
        let ids: BTreeSet<_> = found.iter().flat_map(|(_, ids)| ids.iter().copied()).collect();
        for g in map.values().filter(|g| g.id.0 % 2 == 0) {
            if camera.sees_sphere(&g.mean(), 0.0, 10.0, 0.0) {
                assert!(ids.contains(&g.id));
            }
            let (center, radius) = h.bounds(h.leaf_key(&g.position).unwrap());
            assert_eq!(ids.contains(&g.id), camera.sees_sphere(&center, radius, 10.0, 0.0));
        }
        assert!(ids.len() < 300);
        let distance = |k: NodeKey| (h.bounds(k).0 - camera.pose.center()).norm();
        assert!(found.windows(2).all(|w| distance(w[0].0) <= distance(w[1].0)));
    }

    #[test]
    fn trimming_drops_replaced_originals_before_historical_ones() {
        let (mut h, map) = filled(4, 3);
        let g = |i: u64| map[&GaussianId(i)].clone();
        h.archive(g(0), 1).unwrap();
        h.consolidate(&merge(GaussianId(9), &g(1), &g(2)), vec![g(1), g(2)], 2).unwrap();
        let bytes = g(0).parameter_bytes();
        assert_eq!(h.trim_archive(bytes), 2);
        assert_eq!(h.state(GaussianId(0)), Some(State::Historical));
        assert_eq!(h.state(GaussianId(9)), Some(State::Active));
        assert_eq!(h.trim_archive(0), 1);
        assert_eq!((h.archived(), h.discarded()), (0, 3));
        h.validate().unwrap();
    }

    #[test]
    fn invariants_survive_a_long_random_history() {
        let (mut h, mut map) = filled(300, 4);
        let mut rng = SplitMix64::new(5);
        let mut next = 1000;
        for step in 0..400u64 {
            let live: Vec<_> = {
                let mut v: Vec<_> = h.ids().collect();
                v.sort_unstable();
                v
            };
            let pick = |rng: &mut SplitMix64| live[(rng.next_u64() % live.len() as u64) as usize];
            match rng.next_u64() % 6 {
                0 => h.archive(map[&pick(&mut rng)].clone(), step).unwrap(),
                1 => {
                    let (a, b) = (pick(&mut rng), pick(&mut rng));
                    if a != b {
                        let m = merge(GaussianId(next), &map[&a], &map[&b]);
                        next += 1;
                        h.consolidate(&m, vec![map[&a].clone(), map[&b].clone()], step).unwrap();
                        map.insert(m.id, m);
                    }
                }
                2 => h.evict(pick(&mut rng)).unwrap(),
                3 => {
                    if let Some(id) = h.archive.iter().find(|(_, a)| a.parent.is_none()).map(|(&id, _)| id) {
                        h.retrieve(id).unwrap();
                    }
                }
                4 => {
                    if let Some(&id) = live.iter().find(|&&id| h.state(id) == Some(State::Consolidated)) {
                        h.split(id).unwrap();
                    }
                }
                _ => {
                    h.trim_archive(60 * 56);
                    let g = gaussian(next, [rng.uniform(-3.0, 3.0) as f32; 3]);
                    next += 1;
                    let mut ids = live.clone();
                    let mut positions: Vec<_> = ids.iter().map(|&i| h.position(i).unwrap()).collect();
                    ids.push(g.id);
                    positions.push(g.position);
                    map.insert(g.id, g);
                    h.sync(&ids, &positions).unwrap();
                }
            }
            h.validate().unwrap_or_else(|e| panic!("step {step}: {e}"));
        }
    }
}
