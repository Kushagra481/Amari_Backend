use std::error::Error;
use std::fs::File;
use std::io::BufReader;
use std::time::Instant;

use amari_bench::mock::MockMap;
use amari_bench::world::{exact_without, World};
use amari_core::{Info8, ViewId};
use amari_fim::information::marginal_pose;
use amari_fim::observability::normalize;
use amari_fim::{PosePrior, Whitener};
use amari_policy::session::replay;
use amari_policy::{EvictionOrder, MemoryManager, PolicyConfig};

const USAGE: &str = "usage: amari-bench policies | amari-bench replay <session>";

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["policies"] => policies(),
        ["replay", path] => {
            let start = Instant::now();
            let (updates, different) = replay(&mut BufReader::new(File::open(path)?), None)?;
            println!("{updates} updates replayed in {:.2?}, {different} decisions differ", start.elapsed());
            if different > 0 {
                return Err("the replay does not reproduce the session".into());
            }
            Ok(())
        }
        _ => Err(USAGE.into()),
    }
}

/// One eviction at equal budget from the same map, judged by the exact removal model.
///
/// Consolidation and archiving are off to isolate the choice of what to discard.
fn policies() -> Result<(), Box<dyn Error>> {
    const SEEDS: u64 = 10;
    println!("Mean over {SEEDS} synthetic rooms. Information is the fraction kept in the worst direction");
    println!("and on average, for the least favourable of 6 views. Pixels is the rendered mass kept.");
    println!(
        "{:<8} {:<22} {:>7} {:>8} {:>8} {:>10} {:>9}",
        "budget", "policy", "worst", "average", "pixels", "uncertif.", "ms/update"
    );
    let variants = [
        ("visual", EvictionOrder::Visual, true),
        ("information, average", EvictionOrder::Information, false),
        ("information, worst dir", EvictionOrder::Information, true),
    ];
    for fraction in [0.9, 0.7, 0.5, 0.3] {
        for (name, eviction, directional) in variants {
            let mut sums = [0.0; 5];
            for seed in 0..SEEDS {
                let world = World::room(seed, 2000, 2000, 5.0);
                let mut map = MockMap::default();
                world.surfels.iter().for_each(|s| map.insert(s.gaussian.clone(), s.texture));
                let config = PolicyConfig {
                    budget: (map.active.len() as f64 * fraction) as usize,
                    low_watermark: 1.0,
                    eviction,
                    directional,
                    consolidation: false,
                    archive: false,
                    refinement: false,
                    ..Default::default()
                };
                let mut manager = MemoryManager::new(config)?;
                let full = map.snapshot();
                let ids: Vec<_> = full.iter().map(|(g, _)| g.id).collect();
                let positions: Vec<_> = full.iter().map(|(g, _)| g.position).collect();
                let opacities: Vec<_> = full.iter().map(|(g, _)| g.opacity).collect();
                let views: Vec<_> = (0..6)
                    .map(|i| {
                        let bearing = i as f64 * std::f64::consts::TAU / 6.0;
                        let camera = World::camera([0.3 * bearing.sin(), 0.0, 0.3 * bearing.cos()], bearing);
                        world.measure(ViewId(i), &camera, &full)
                    })
                    .collect();
                let window: Vec<_> = (0..6).map(ViewId).collect();
                let start = Instant::now();
                manager.begin(0, &ids, &positions, &opacities, &window)?;
                for v in &views {
                    manager.observe(&v.info)?;
                }
                manager.plan()?;
                let decision = manager.decide(Vec::new())?.clone();
                let elapsed = start.elapsed().as_secs_f64() * 1e3;
                map.apply(&decision)?;
                let kept: Vec<bool> = ids.iter().map(|id| map.active.contains_key(id)).collect();
                let (mut worst, mut average, mut pixels) = (1.0f64, 1.0f64, 1.0f64);
                for v in &views {
                    let pose =
                        |f: &Info8| normalize(&marginal_pose(f).expect("full rank exposure"), v.info.median_depth);
                    let whitener = Whitener::new(&pose(&v.pixels.total()), &PosePrior::default()).expect("PSD");
                    let after = pose(&exact_without(v, &|i| !kept[i]));
                    worst = worst.min(whitener.min_retained(&after));
                    average = average.min((-whitener.log_det_loss(&after) / 6.0).exp());
                    let mass = |keep: bool| -> f64 {
                        let part = v.info.ids.iter().zip(&v.info.visual);
                        part.filter(|(id, _)| !keep || map.active.contains_key(id)).map(|(_, &m)| m as f64).sum()
                    };
                    pixels = pixels.min(mass(true) / mass(false));
                }
                let uncertified = decision.report.uncertified as f64 / decision.evict.len().max(1) as f64;
                for (sum, value) in sums.iter_mut().zip([worst, average, pixels, uncertified, elapsed]) {
                    *sum += value / SEEDS as f64;
                }
            }
            println!(
                "{:<8} {:<22} {:>7.3} {:>8.3} {:>8.3} {:>9.0}% {:>9.0}",
                format!("{:.0}%", fraction * 100.0),
                name,
                sums[0],
                sums[1],
                sums[2],
                sums[3] * 100.0,
                sums[4]
            );
        }
    }
    Ok(())
}
