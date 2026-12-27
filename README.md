# Amari

A memory backend for Gaussian splatting SLAM, written in Rust and connected to an unmodified
[MonoGS](https://github.com/muskie82/MonoGS). It keeps the map within a fixed number of Gaussians and decides what to keep by
what the camera pose estimate depends on, not only by what is visible.

**Status: research prototype.** It runs end to end on TUM RGB-D. An advantage in localisation over simpler pruning has *not*
been shown; see [preliminary results](docs/experiments.md).

## What it does

- Computes the Fisher information of the camera pose for MonoGS's own residual, and which directions are poorly observed.
- Attributes that information to individual Gaussians, occlusion included, and bounds what removing any *set* of them costs.
- Stores the map in a sparse voxel hierarchy: archives what is out of view, merges what is redundant, retrieves what returns.
- Becomes more careful when tracking residuals rise, with hysteresis.

## Try it without a GPU

Needs Rust and a linker.

```bash
cargo test --workspace --exclude amari-bridge
cargo run --release -p amari-bench policies
```

## Run it with MonoGS

Needs Linux or WSL2, an NVIDIA GPU, `uv`, `g++`, cargo and a [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)
sequence.

```bash
bash scripts/setup_monogs_env.sh
bash scripts/build_bridge.sh
~/amari-monogs/venv/bin/python integration/monogs/run_experiment.py \
  --dataset <path to rgbd_dataset_freiburg1_desk> --variant amari --budget 3000 --frames 200 --output runs/amari.json
```

Details are in [integration/monogs](integration/monogs/README.md).

## Documentation

| Document | Content |
| --- | --- |
| [Architecture](docs/architecture.md) | How MonoGS works, where Amari attaches, storage design |
| [Mathematical model](docs/mathematical_model.md) | Information, attribution, bounds, and their assumptions |
| [Integration](docs/integration.md) | Interface, versioning, safety |
| [Experiments](docs/experiments.md) | Protocol, preliminary results, limitations |
| [Related work](docs/related_work.md) | What already exists and what is left to claim |

## Licence

Amari is MIT licensed. MonoGS and its rasterizer are not included; the setup script downloads them, and their own
non-commercial licences apply.
