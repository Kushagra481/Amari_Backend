//! Memory decisions on synthetic worlds with known answers.

use std::collections::{BTreeSet, HashSet};

use amari_bench::mock::MockMap;
use amari_bench::world::{exact_without, World};
use amari_core::{Error, GaussianId, Info8, ViewId};
use amari_fim::information::marginal_pose;
use amari_fim::observability::normalize;
use amari_fim::{PosePrior, Whitener};
use amari_memory::State;
use amari_policy::session::{read_record, replay, write_record, Record, FORMAT};
use amari_policy::{EvictionOrder, MemoryManager, Mode, PolicyConfig};

/// Evictions only, so a test sees the ordering and nothing else.
fn evict_only(budget: usize, eviction: EvictionOrder) -> PolicyConfig {
    PolicyConfig {
        budget,
        low_watermark: 1.0,
        eviction,
        consolidation: false,
        archive: false,
        refinement: false,
        feedback: false,
        ..Default::default()
    }
}

fn mock(world: &World) -> MockMap {
    let mut map = MockMap::default();
    world.surfels.iter().for_each(|s| map.insert(s.gaussian.clone(), s.texture));
    map
}

/// A blank wall ahead with a few small high-contrast marks on it.
fn marked_wall() -> (World, BTreeSet<GaussianId>) {
    let mut world = World::default();
    for i in 0..18 {
        for j in 0..14 {
            world.add([-1.7 + 0.2 * i as f64, -1.3 + 0.2 * j as f64, 2.5], 0.12, 0.0005, 0.5);
        }
    }
    let marks =
        [[-1.0, -0.7], [1.0, -0.7], [-1.0, 0.7], [1.0, 0.7], [0.1, 0.2], [0.5, -0.4], [-0.4, 0.5], [-0.3, -0.5]];
    let ids = marks.iter().map(|m| world.add([m[0], m[1], 2.45], 0.015, 0.3, 0.9)).collect();
    (world, ids)
}

#[test]
fn small_marks_that_fix_the_pose_survive_information_guided_eviction_only() {
    let (world, marks) = marked_wall();
    let camera = World::camera([0.0; 3], 0.0);
    let kept = |order| {
        let mut map = mock(&world);
        let mut manager = MemoryManager::new(evict_only(world.surfels.len() - 40, order)).unwrap();
        map.step(&mut manager, &world, ViewId(0), &camera, &[ViewId(0)]).unwrap();
        assert_eq!(map.active.len(), world.surfels.len() - 40);
        marks.iter().filter(|id| map.active.contains_key(id)).count()
    };
    assert_eq!(kept(EvictionOrder::Information), marks.len());
    assert_eq!(kept(EvictionOrder::Visual), 0);
}

#[test]
fn a_certified_eviction_keeps_its_promise_under_the_exact_model() {
    for seed in 0..5 {
        let world = World::room(seed, 800, 800, 5.0);
        let camera = World::camera([0.0; 3], 0.4);
        for directional in [true, false] {
            let config = PolicyConfig { directional, ..evict_only(1520, EvictionOrder::Information) };
            let growth = config.max_std_growth;
            let mut map = mock(&world);
            let before = map.snapshot();
            let mut manager = MemoryManager::new(config).unwrap();
            let (decision, m) = map.step(&mut manager, &world, ViewId(0), &camera, &[ViewId(0)]).unwrap();
            assert_eq!((decision.evict.len(), decision.report.uncertified), (80, 0));
            let pose = |f: &Info8| normalize(&marginal_pose(f).unwrap(), m.info.median_depth);
            let whitener = Whitener::new(&pose(&m.pixels.total()), &PosePrior::default()).unwrap();
            let after = pose(&exact_without(&m, &|i| !map.active.contains_key(&before[i].0.id)));
            let kept =
                if directional { whitener.min_retained(&after) } else { (-whitener.log_det_loss(&after) / 6.0).exp() };
            assert!(kept >= growth.powi(-2) - 1e-6, "seed {seed}: {kept}");
        }
    }
}

/// Walks around the room twice with every mechanism enabled.
fn walk(config: PolicyConfig, steps: i64) -> (MemoryManager, MockMap, Vec<amari_policy::Decision>) {
    let world = World::room(3, 1200, 1200, 5.0);
    let mut unseen = world.surfels.clone();
    let mut map = MockMap::default();
    let mut manager = MemoryManager::new(config).unwrap();
    let mut window: Vec<ViewId> = Vec::new();
    let mut decisions = Vec::new();
    for i in 0..steps {
        let camera = World::camera([0.0; 3], i as f64 * std::f64::consts::TAU / 20.0);
        // MonoGS adds Gaussians where a new keyframe looks.
        unseen.retain(|s| {
            let visible = camera.sees_sphere(&s.gaussian.mean(), 0.0, 10.0, 0.0);
            if visible {
                map.insert(s.gaussian.clone(), s.texture);
            }
            !visible
        });
        window.insert(0, ViewId(i));
        window.truncate(4);
        let before = map.active.len();
        let (decision, _) = map.step(&mut manager, &world, ViewId(i), &camera, &window).unwrap();
        manager.store().validate().unwrap();
        assert_eq!(decision.report.active_before, before);
        assert_eq!(decision.report.active_after, map.active.len());
        assert_eq!(manager.store().active(), map.active.len());
        decisions.push(decision);
    }
    (manager, map, decisions)
}

fn full(budget: usize) -> PolicyConfig {
    PolicyConfig { budget, ..Default::default() }
}

#[test]
fn the_budget_holds_through_a_long_walk() {
    let (_, _, decisions) = walk(full(900), 40);
    assert!(decisions.iter().all(|d| d.report.active_after <= 900));
    assert!(decisions.iter().any(|d| !d.archive.is_empty()));
    assert!(decisions.iter().any(|d| !d.retrieve.is_empty()));
}

#[test]
fn decisions_name_every_gaussian_at_most_once() {
    for decision in walk(full(700), 25).2 {
        let removed: Vec<_> = decision.removed().collect();
        assert_eq!(removed.len(), removed.iter().collect::<HashSet<_>>().len());
        assert!(decision.refine.iter().all(|id| !removed.contains(id)));
        let inserted: Vec<_> = decision.inserted().map(|g| g.id).collect();
        assert_eq!(inserted.len(), inserted.iter().collect::<HashSet<_>>().len());
    }
}

#[test]
fn decisions_are_deterministic() {
    assert_eq!(walk(full(800), 25).2, walk(full(800), 25).2);
}

#[test]
fn a_region_out_of_view_is_archived_and_returns_unchanged() {
    let (_, _, decisions) = walk(full(900), 40);
    let world = World::room(3, 1200, 1200, 5.0);
    let mut away = HashSet::new();
    let mut returned = 0;
    for d in &decisions {
        for g in d.retrieve.iter().filter(|g| (g.id.0 as usize) < world.surfels.len()) {
            assert!(away.remove(&g.id));
            assert_eq!(*g, world.surfels[g.id.0 as usize].gaussian);
            returned += 1;
        }
        away.extend(d.archive.iter().copied());
    }
    assert!(returned > 100, "{returned}");
}

#[test]
fn without_an_archive_nothing_is_stored() {
    let config = PolicyConfig { archive: false, consolidation: false, ..full(900) };
    let (manager, _, decisions) = walk(config, 25);
    assert_eq!(manager.store().archived(), 0);
    assert!(decisions.iter().all(|d| d.archive.is_empty() && d.retrieve.is_empty() && d.consolidate.is_empty()));
}

#[test]
fn updates_must_follow_the_protocol() {
    let (world, _) = marked_wall();
    let mut map = mock(&world);
    let mut manager = MemoryManager::new(full(100)).unwrap();
    assert!(matches!(manager.plan(), Err(Error::Sequence(_))));
    let camera = World::camera([0.0; 3], 0.0);
    let (decision, m) = map.step(&mut manager, &world, ViewId(0), &camera, &[ViewId(0)]).unwrap();
    // A decision applies to one version of the map only.
    assert!(matches!(map.apply(&decision), Err(Error::StaleVersion { .. })));
    assert!(matches!(manager.begin(0, &[], &[], &[], &[]), Err(Error::StaleVersion { .. })));
    // A view that mentions Gaussians the snapshot lacks is rejected.
    manager.begin(map.version, &[], &[], &[], &[]).unwrap();
    assert!(matches!(manager.observe(&m.info), Err(Error::UnknownGaussian(_))));
    assert!(matches!(manager.commit(9), Err(Error::Sequence(_))));
}

#[test]
fn an_aborted_update_changes_nothing() {
    let (world, _) = marked_wall();
    let map = mock(&world);
    let mut manager = MemoryManager::new(full(100)).unwrap();
    let full_map = map.snapshot();
    let ids: Vec<_> = full_map.iter().map(|(g, _)| g.id).collect();
    let positions: Vec<_> = full_map.iter().map(|(g, _)| g.position).collect();
    let m = world.measure(ViewId(0), &World::camera([0.0; 3], 0.0), &full_map);
    manager.begin(0, &ids, &positions, &vec![0.9; ids.len()], &[ViewId(0)]).unwrap();
    manager.observe(&m.info).unwrap();
    let needed: HashSet<_> = manager.plan().unwrap().into_iter().collect();
    let parameters = full_map.iter().filter(|(g, _)| needed.contains(&g.id)).map(|(g, _)| g.clone());
    assert!(manager.decide(parameters.collect()).unwrap().removed().count() > 0);
    manager.abort();
    assert!(ids.iter().all(|&id| manager.store().state(id) == Some(State::Active)));
    assert_eq!(manager.store().archived(), 0);
}

#[test]
fn losing_texture_switches_to_guarded_mode() {
    let world = World::room(3, 1200, 1200, 5.0);
    let mut map = mock(&world);
    let mut manager = MemoryManager::new(full(10_000)).unwrap();
    let camera = World::camera([0.0; 3], 0.4);
    for i in 0..5 {
        let (d, _) = map.step(&mut manager, &world, ViewId(i), &camera, &[ViewId(i)]).unwrap();
        assert_eq!(d.report.mode, Mode::Normal);
    }
    map.active.values_mut().for_each(|(_, texture)| *texture *= 0.2);
    let (d, _) = map.step(&mut manager, &world, ViewId(5), &camera, &[ViewId(5)]).unwrap();
    assert_eq!(d.report.mode, Mode::Guarded);
}

#[test]
fn a_recorded_session_replays_to_the_same_decisions() {
    let world = World::room(1, 400, 400, 5.0);
    let mut map = mock(&world);
    let config = full(500);
    let mut manager = MemoryManager::new(config.clone()).unwrap();
    let mut file = Vec::new();
    write_record(&mut file, &Record::Header { format: FORMAT, config }).unwrap();
    for i in 0..4 {
        let snapshot = map.snapshot();
        let ids: Vec<_> = snapshot.iter().map(|(g, _)| g.id).collect();
        let positions: Vec<_> = snapshot.iter().map(|(g, _)| g.position).collect();
        let opacities = vec![0.9; ids.len()];
        let view = world.measure(ViewId(i), &World::camera([0.0; 3], i as f64), &snapshot).info;
        let window = vec![ViewId(i)];
        let version = map.version;
        manager.begin(version, &ids, &positions, &opacities, &window).unwrap();
        manager.observe(&view).unwrap();
        let parameters: Vec<_> = manager.plan().unwrap().iter().map(|id| map.active[id].0.clone()).collect();
        let decision = manager.decide(parameters.clone()).unwrap().clone();
        map.apply(&decision).unwrap();
        manager.commit(map.version).unwrap();
        let record = Record::Update {
            version,
            ids,
            positions,
            opacities,
            window,
            views: vec![view],
            parameters,
            committed: map.version,
            decision: Box::new(decision),
        };
        write_record(&mut file, &record).unwrap();
    }
    assert_eq!(replay(&mut file.as_slice(), None).unwrap(), (4, 0));
    assert!(replay(&mut &file[..file.len() - 3], None).is_err());
    assert!(read_record(&mut [0xffu8; 12].as_slice()).is_err());
}
