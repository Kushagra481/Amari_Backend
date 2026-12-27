use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use amari_core::{Error, Gaussian, GaussianId, Result, ViewId, ViewInformation};
use amari_memory::consolidation::color_distance;
use amari_memory::{merge, merge_cost, Hierarchy, NodeKey, State, MAX_MERGE_COST};

use crate::config::{EvictionOrder, PolicyConfig};
use crate::decisions::{Decision, Importance, Merge, Report};
use crate::feedback::{Feedback, Mode};
use crate::views::{most_redundant, Certificate, ReferenceView};

/// First identity Amari hands out itself. MonoGS-side counters stay below it.
pub const FIRST_OWN_ID: u64 = 1 << 62;

/// Smallest photometric difference worth keeping when no residual is available: one 8-bit step.
const MIN_COLOR_TOLERANCE: f64 = 1.0 / 255.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Idle,
    Observing,
    Planned,
    Decided,
}

#[derive(Debug, Clone, Default)]
struct Plan {
    retrieve: Vec<GaussianId>,
    archive: Vec<GaussianId>,
    consolidate: Vec<NodeKey>,
}

#[derive(Debug)]
pub struct MemoryManager {
    config: PolicyConfig,
    store: Hierarchy,
    feedback: Feedback,
    views: HashMap<ViewId, ReferenceView>,
    window: Vec<ViewId>,
    opacity: HashMap<GaussianId, f32>,
    version: u64,
    update: u64,
    next_id: u64,
    phase: Phase,
    plan: Plan,
    pending: Option<(Decision, Vec<Gaussian>)>,
}

/// Largest shares of a Gaussian over all reference views.
#[derive(Debug, Clone, Copy, Default)]
struct Role {
    visual: f32,
    pose: f32,
    important_visual: bool,
    important_pose: bool,
}

impl Role {
    /// A Gaussian matters as much as its most important role. Both are fractions of a view, so they
    /// compare without weights.
    fn value(&self) -> f32 {
        self.visual.max(self.pose)
    }

    fn importance(&self) -> Importance {
        match (self.important_pose, self.important_visual) {
            (true, true) => Importance::Both,
            (true, false) => Importance::Localization,
            (false, true) => Importance::Visual,
            (false, false) => Importance::Redundant,
        }
    }
}

impl MemoryManager {
    pub fn new(config: PolicyConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            store: Hierarchy::new(config.hierarchy)?,
            feedback: Feedback::new(config.feedback_config),
            config,
            views: HashMap::new(),
            window: Vec::new(),
            opacity: HashMap::new(),
            version: 0,
            update: 0,
            next_id: FIRST_OWN_ID,
            phase: Phase::Idle,
            plan: Plan::default(),
            pending: None,
        })
    }

    pub fn config(&self) -> &PolicyConfig {
        &self.config
    }

    pub fn store(&self) -> &Hierarchy {
        &self.store
    }

    pub fn view(&self, id: ViewId) -> Option<&ReferenceView> {
        self.views.get(&id)
    }

    pub fn version(&self) -> u64 {
        self.version
    }

    fn expect(&self, phase: Phase, message: &'static str) -> Result<()> {
        if self.phase == phase {
            Ok(())
        } else {
            Err(Error::Sequence(message))
        }
    }

    /// Starts an update from a snapshot of the active map. `window` lists MonoGS's keyframes, newest
    /// first. `version` must be larger than that of the last committed map.
    pub fn begin(
        &mut self,
        version: u64,
        ids: &[GaussianId],
        positions: &[[f32; 3]],
        opacities: &[f32],
        window: &[ViewId],
    ) -> Result<()> {
        self.expect(Phase::Idle, "begin: the previous update is unfinished")?;
        if self.update > 0 && version < self.version {
            return Err(Error::StaleVersion { given: version, current: self.version });
        }
        amari_core::error::check_len("opacities", ids.len(), opacities.len())?;
        if let Some(id) = ids.iter().find(|id| id.0 >= FIRST_OWN_ID && self.store.state(**id).is_none()) {
            return Err(Error::Invalid { what: "Gaussian id", reason: format!("{id:?} is reserved for Amari") });
        }
        let change = self.store.sync(ids, positions)?;
        for id in &change.removed {
            self.views.values_mut().for_each(|v| v.forget(*id));
        }
        self.opacity = ids.iter().copied().zip(opacities.iter().copied()).collect();
        self.window = window.to_vec();
        self.version = version;
        self.update += 1;
        self.phase = Phase::Observing;
        Ok(())
    }

    /// Adds or refreshes a reference view. The view must show the map passed to `begin`.
    pub fn observe(&mut self, info: &ViewInformation) -> Result<()> {
        self.expect(Phase::Observing, "observe: call begin first")?;
        if let Some(&id) = info.ids.iter().find(|&&id| self.store.leaf(id).is_none()) {
            return Err(Error::UnknownGaussian(id));
        }
        let view = ReferenceView::new(info, &self.config.prior, self.update)?;
        self.store.mark_seen(view.shares().map(|(id, _)| id), self.update);
        self.views.insert(info.view, view);
        while self.views.len() > self.config.max_reference_views {
            match most_redundant(&self.views, &self.window) {
                Some(v) => self.views.remove(&v),
                None => break,
            };
        }
        Ok(())
    }

    fn current(&self) -> Option<&ReferenceView> {
        self.window.first().and_then(|v| self.views.get(v))
    }

    fn target(&self) -> usize {
        (self.config.budget as f64 * self.config.low_watermark) as usize
    }

    /// Decides which regions to retrieve, archive and consolidate, and returns the Gaussians whose
    /// parameters `decide` needs for that.
    pub fn plan(&mut self) -> Result<Vec<GaussianId>> {
        self.expect(Phase::Observing, "plan: call begin first")?;
        let mode = match self.current() {
            Some(view) if self.config.feedback && view.measured == self.update => {
                self.feedback.update(view.observability.worst_std, view.residual)
            }
            _ => self.feedback.mode(),
        };
        let guarded = mode == Mode::Guarded;
        let margin = if guarded { self.config.archive_margin } else { 0.0 };
        let mut plan = Plan::default();

        if self.config.archive {
            if let Some(view) = self.current() {
                // At most a quarter of the budget per update: a revisit should not flush the window.
                let limit = self.config.budget / 4;
                for (_, ids) in self.store.visible_archive(&view.camera, self.config.far, margin) {
                    if plan.retrieve.len() + ids.len() > limit {
                        break;
                    }
                    plan.retrieve.extend(ids);
                }
            }
        }
        let expected = self.store.active() + plan.retrieve.len();
        let mut excess = if expected > self.config.budget { expected - self.target() } else { 0 };

        if excess > 0 && self.config.archive {
            // Leave a wider border than retrieval uses, wider still when tracking struggles.
            let border = self.config.archive_margin * if guarded { 2.0 } else { 1.0 };
            let cameras: Vec<_> = self.window.iter().filter_map(|v| self.views.get(v)).map(|v| v.camera).collect();
            if !cameras.is_empty() {
                let mut hidden: Vec<(u64, NodeKey, usize)> = self
                    .store
                    .level(0)
                    .filter(|leaf| leaf.active > 0)
                    .filter(|leaf| {
                        let (center, radius) = self.store.bounds(leaf.key);
                        !cameras.iter().any(|c| c.sees_sphere(&center, radius, self.config.far, border))
                    })
                    .map(|leaf| (leaf.last_seen, leaf.key, leaf.active))
                    .collect();
                hidden.sort_unstable();
                for (_, key, count) in hidden {
                    if excess == 0 {
                        break;
                    }
                    plan.archive.extend(self.store.members(key));
                    excess = excess.saturating_sub(count);
                }
            }
        }
        if excess > 0 && self.config.consolidation {
            let archived: HashSet<_> = plan.archive.iter().copied().collect();
            let mut dense: Vec<(std::cmp::Reverse<usize>, NodeKey)> = self
                .store
                .level(0)
                .filter(|leaf| leaf.active > 1)
                .map(|leaf| (std::cmp::Reverse(leaf.active), leaf.key))
                .collect();
            dense.sort_unstable();
            // One merge frees one slot and needs a pair, and most pairs are rejected.
            let mut candidates = 0;
            for (count, key) in dense {
                if candidates > 4 * excess {
                    break;
                }
                if self.store.members(key).iter().any(|id| archived.contains(id)) {
                    continue;
                }
                candidates += count.0;
                plan.consolidate.push(key);
            }
        }
        let needed =
            plan.archive.iter().copied().chain(plan.consolidate.iter().flat_map(|&k| self.store.members(k))).collect();
        self.plan = plan;
        self.phase = Phase::Planned;
        Ok(needed)
    }

    fn roles(&self) -> HashMap<GaussianId, Role> {
        let mut roles: HashMap<GaussianId, Role> = HashMap::with_capacity(self.store.active());
        for view in self.views.values() {
            let mut count = 0usize;
            let (mut visual, mut pose) = (0.0f64, 0.0f64);
            for (_, s) in view.shares() {
                count += 1;
                visual += s.visual as f64;
                pose += if self.config.directional { s.worst } else { s.mean } as f64;
            }
            let equal = |sum: f64| (sum / count.max(1) as f64) as f32;
            let (equal_visual, equal_pose) = (equal(visual), equal(pose));
            for (id, s) in view.shares() {
                let share = if self.config.directional { s.worst } else { s.mean };
                let role = roles.entry(id).or_default();
                role.visual = role.visual.max(s.visual);
                role.pose = role.pose.max(share);
                role.important_visual |= s.visual > equal_visual;
                role.important_pose |= share > equal_pose;
            }
        }
        roles
    }

    /// Completes the plan. `parameters` holds the Gaussians that `plan` asked for.
    pub fn decide(&mut self, parameters: Vec<Gaussian>) -> Result<&Decision> {
        self.expect(Phase::Planned, "decide: call plan first")?;
        let parameters: BTreeMap<GaussianId, Gaussian> = parameters.into_iter().map(|g| (g.id, g)).collect();
        let needed = self.plan.archive.iter().copied();
        for id in needed.chain(self.plan.consolidate.iter().flat_map(|&k| self.store.members(k))) {
            if !parameters.contains_key(&id) {
                return Err(Error::UnknownGaussian(id));
            }
        }
        let roles = self.roles();
        let mut decision = Decision { version: self.version, ..Default::default() };
        for &id in &self.plan.retrieve {
            let archived = self.store.archived_gaussian(id).ok_or(Error::UnknownGaussian(id))?;
            decision.retrieve.push(archived.gaussian.clone());
        }
        decision.archive.clone_from(&self.plan.archive);
        let mut kept: Vec<Gaussian> = self.plan.archive.iter().map(|id| parameters[id].clone()).collect();

        let expected = self.store.active() + decision.retrieve.len() - decision.archive.len();
        let over = self.store.active() + decision.retrieve.len() > self.config.budget;
        let mut excess = if over { expected.saturating_sub(self.target()) } else { 0 };

        let mut busy: HashSet<GaussianId> = decision.archive.iter().copied().collect();
        if excess > 0 && !self.plan.consolidate.is_empty() {
            for (a, b) in self.mergeable(&parameters).into_iter().take(excess) {
                let parent = merge(GaussianId(self.next_id), &parameters[&a], &parameters[&b]);
                self.next_id += 1;
                kept.extend([parameters[&a].clone(), parameters[&b].clone()]);
                busy.extend([a, b]);
                decision.consolidate.push(Merge { parent, children: vec![a, b] });
            }
            excess -= decision.consolidate.len();
        }
        let mut uncertified = 0;
        if excess > 0 {
            (decision.evict, uncertified) = self.choose_evictions(excess, &busy, &roles);
            busy.extend(decision.evict.iter().copied());
        }
        let mut active_after = self.store.active() + decision.inserted().count() - decision.removed().count();
        if self.config.refinement {
            self.choose_refinements(&mut decision, &busy, &roles, active_after);
            active_after = self.store.active() + decision.inserted().count() - decision.removed().count();
        }

        let mut importance = [0; 4];
        for id in self.store.ids() {
            let role = roles.get(&id).copied().unwrap_or_default();
            importance[role.importance() as usize] += 1;
        }
        let evicted: HashSet<_> = decision.evict.iter().copied().collect();
        let (guaranteed, weakest_view) = self
            .views
            .iter()
            .map(|(&id, view)| {
                let mut trial = view.clone();
                evicted.iter().for_each(|&g| trial.evict(g));
                (trial.guaranteed(&Default::default(), true), Some(id))
            })
            .fold((1.0, None), |best, item| if item.0 < best.0 { item } else { best });
        decision.report = Report {
            update: self.update,
            mode: self.feedback.mode(),
            active_before: self.store.active(),
            active_after,
            archived: self.store.archived(),
            archive_bytes: self.store.archive_bytes(),
            discarded: self.store.discarded(),
            uncertified,
            guaranteed,
            weakest_view,
            observability: self.current().map(|v| v.observability.clone()),
            importance,
        };
        self.phase = Phase::Decided;
        Ok(&self.pending.insert((decision, kept)).0)
    }

    /// Disjoint pairs that one Gaussian can represent, most similar first.
    fn mergeable(&self, parameters: &BTreeMap<GaussianId, Gaussian>) -> Vec<(GaussianId, GaussianId)> {
        // Colours closer than the photometric noise are indistinguishable to the tracker.
        let tolerance = self.current().map_or(0.0, |v| v.residual).max(MIN_COLOR_TOLERANCE);
        let mut pairs = Vec::new();
        for &leaf in &self.plan.consolidate {
            let members = self.store.members(leaf);
            for (i, a) in members.iter().enumerate() {
                for b in &members[i + 1..] {
                    let (ga, gb) = (&parameters[a], &parameters[b]);
                    if color_distance(ga, gb) > tolerance {
                        continue;
                    }
                    let cost = merge_cost(ga, gb);
                    if cost <= MAX_MERGE_COST {
                        pairs.push((cost, *a, *b));
                    }
                }
            }
        }
        pairs.sort_by(|x, y| x.0.total_cmp(&y.0).then((x.1, x.2).cmp(&(y.1, y.2))));
        let mut used = BTreeSet::new();
        pairs.retain(|&(_, a, b)| !used.contains(&a) && !used.contains(&b) && used.insert(a) && used.insert(b));
        pairs.into_iter().map(|(_, a, b)| (a, b)).collect()
    }

    /// Picks `count` Gaussians to discard and says how many of them no certificate covers.
    fn choose_evictions(
        &self,
        count: usize,
        busy: &HashSet<GaussianId>,
        roles: &HashMap<GaussianId, Role>,
    ) -> (Vec<GaussianId>, usize) {
        let role = |id: GaussianId| roles.get(&id).copied().unwrap_or_default();
        let opacity = |id: GaussianId| self.opacity.get(&id).copied().unwrap_or(0.0);
        // Opacity breaks ties, notably among Gaussians that no reference view sees.
        let ordered = |key: &dyn Fn(GaussianId) -> f32| {
            let mut ids: Vec<(f32, f32, GaussianId)> =
                self.store.ids().filter(|id| !busy.contains(id)).map(|id| (key(id), opacity(id), id)).collect();
            ids.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
            ids.into_iter().map(|(_, _, id)| id)
        };
        match self.config.eviction {
            EvictionOrder::Opacity => return (ordered(&|id| opacity(id)).take(count).collect(), 0),
            EvictionOrder::Visual => return (ordered(&|id| role(id).visual).take(count).collect(), 0),
            EvictionOrder::Information => {}
        }
        let certificate = Certificate {
            std_growth: match self.feedback.mode() {
                Mode::Normal => self.config.max_std_growth,
                Mode::Guarded => self.config.guarded_std_growth,
            },
            directional: self.config.directional,
        };
        let mut views: Vec<ReferenceView> = self.views.values().cloned().collect();
        let mut seen_by: HashMap<GaussianId, Vec<usize>> = HashMap::new();
        for (i, view) in views.iter().enumerate() {
            for (id, _) in view.shares() {
                seen_by.entry(id).or_default().push(i);
            }
        }
        let mut evict = Vec::with_capacity(count);
        let mut chosen = HashSet::new();
        for id in ordered(&|id| role(id).visual) {
            if evict.len() == count {
                return (evict, 0);
            }
            let observers = seen_by.get(&id).map(Vec::as_slice).unwrap_or(&[]);
            if observers.iter().all(|&i| views[i].allows(id, &certificate)) {
                observers.iter().for_each(|&i| views[i].evict(id));
                evict.push(id);
                chosen.insert(id);
            }
        }
        // The budget is hard. What is left loses the least of either kind of importance.
        let uncertified = count - evict.len();
        evict.extend(ordered(&|id| role(id).value()).filter(|id| !chosen.contains(id)).take(uncertified));
        (evict, uncertified)
    }

    /// Adds detail where Gaussians that carry pose information render badly.
    fn choose_refinements(
        &self,
        decision: &mut Decision,
        busy: &HashSet<GaussianId>,
        roles: &HashMap<GaussianId, Role>,
        active: usize,
    ) {
        let Some(view) = self.current().filter(|v| v.measured == self.update) else { return };
        let room = self.config.budget.saturating_sub(active);
        let limit = room.min((self.config.budget as f64 * self.config.refine_fraction) as usize);
        let mut errors: Vec<f32> = view.shares().map(|(_, s)| s.error).collect();
        if limit == 0 || errors.is_empty() {
            return;
        }
        let middle = errors.len() / 2;
        let median = *errors.select_nth_unstable_by(middle, f32::total_cmp).1;
        let mut deviations: Vec<f32> = errors.iter().map(|e| (e - median).abs()).collect();
        // Median absolute deviation scaled to a standard deviation; beyond three is an outlier.
        let deviation = 1.4826 * *deviations.select_nth_unstable_by(middle, f32::total_cmp).1;
        let threshold = median + 3.0 * deviation;
        let mut candidates: Vec<(f32, GaussianId)> = view
            .shares()
            .filter(|(id, s)| {
                s.error > threshold && !busy.contains(id) && roles.get(id).is_some_and(|r| r.important_pose)
            })
            .map(|(id, s)| (s.error * s.visual, id))
            .collect();
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut added = 0;
        for (_, id) in candidates {
            // Splitting replaces one Gaussian by two or by its originals.
            let originals = self.store.originals(id);
            let growth = if self.store.state(id) == Some(State::Consolidated) { originals.len() - 1 } else { 1 };
            if added + growth > limit {
                break;
            }
            added += growth;
            if originals.is_empty() {
                decision.refine.push(id);
            } else {
                let fine = originals.iter().filter_map(|&o| self.store.archived_gaussian(o));
                decision.split.push((id, fine.map(|a| a.gaussian.clone()).collect()));
            }
        }
    }

    /// Confirms that MonoGS applied the pending decision and that its map now has `version`.
    pub fn commit(&mut self, version: u64) -> Result<()> {
        self.expect(Phase::Decided, "commit: call decide first")?;
        if version <= self.version {
            return Err(Error::StaleVersion { given: version, current: self.version });
        }
        let (decision, kept) = self.pending.take().expect("a decided update has a decision");
        let mut kept: HashMap<GaussianId, Gaussian> = kept.into_iter().map(|g| (g.id, g)).collect();
        for g in &decision.retrieve {
            self.store.retrieve(g.id)?;
        }
        for id in &decision.archive {
            let gaussian = kept.remove(id).ok_or(Error::UnknownGaussian(*id))?;
            self.store.archive(gaussian, self.update)?;
        }
        for m in &decision.consolidate {
            let originals = m.children.iter().filter_map(|c| kept.remove(c)).collect();
            self.store.consolidate(&m.parent, originals, self.update)?;
            self.views.values_mut().for_each(|v| v.merge(m.parent.id, &m.children));
        }
        for &id in &decision.evict {
            self.store.evict(id)?;
            self.views.values_mut().for_each(|v| v.evict(id));
        }
        for (id, _) in &decision.split {
            self.store.split(*id)?;
            // The originals have no measurement of their own until a view is measured again.
            self.views.values_mut().for_each(|v| v.forget(*id));
        }
        self.store.trim_archive(self.config.archive_bytes);
        self.version = version;
        self.phase = Phase::Idle;
        Ok(())
    }

    /// Drops the current update. The store keeps the snapshot from `begin` and nothing else.
    pub fn abort(&mut self) {
        self.pending = None;
        self.plan = Plan::default();
        self.phase = Phase::Idle;
    }
}
