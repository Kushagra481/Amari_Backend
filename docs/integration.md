# Integration with MonoGS

MonoGS stays an external checkout and none of its files change. The adapter in `integration/monogs` subclasses
`GaussianModel` and `BackEnd` and calls the Rust module `amari`.

## Setup

Needs Linux or WSL2, an NVIDIA GPU, `uv` and `g++`. No system CUDA toolkit is required.

```bash
bash scripts/setup_monogs_env.sh   # MonoGS, its rasterizer and an isolated environment in ~/amari-monogs
bash scripts/build_bridge.sh       # builds and installs the Python module; needs cargo
bash scripts/test_python.sh        # bridge and integration tests
```

`simple-knn`, a MonoGS submodule, can no longer be cloned. `compat/simple_knn` computes the one function MonoGS uses.

## Interface choice

| Option | Assessment |
| --- | --- |
| **PyO3** (chosen) | A function call. NumPy buffers are read in place, errors become exceptions, one wheel to install. |
| MessagePack or JSON over IPC | Would copy the 36 information planes (44 MB per view) twice and add a process to supervise. |
| C FFI | What PyO3 does, without its type and lifetime checks. |

MessagePack is used for what it is good at: `--record` stores the inputs of every update, and `amari-bench replay`
reproduces the decisions without GPU or MonoGS.

## One update

Runs in the backend once per keyframe, after mapping and before the frontend gets the new map.

| Call | Data | Size for 10 000 Gaussians |
| --- | --- | --- |
| `begin(version, ids, positions, opacities, window)` | identity, position, opacity of all | 240 KB |
| `pixel_information(...)` | rendered and observed frame in, `F_p` out | 48 MB per view |
| `observe(...)` | attribution of the visible Gaussians | about 1 MB per view |
| `plan()` | ids whose parameters are needed | a few KB |
| `decide(parameters)` | those parameters in, the decision out | proportional to the change |
| `commit(version)` | the new map version | - |

Positions of all Gaussians are sent once per keyframe because mapping has moved them all. Full parameters are sent only for
Gaussians about to leave MonoGS.

## Safety

- **Identities.** `gaussians.py` assigns 64-bit ids in `densification_postfix` and filters them in `prune_points`. Ids from
  `2^62` upwards are Amari's own, for consolidated Gaussians. A retrieved Gaussian gets its old id back.
- **Versions.** Every change of the rows increments `map_version`. A decision names the version it is for; the adapter
  refuses any other, and `commit` refuses a version that is not newer.
- **All or nothing.** `apply` resolves every id before the first change. On any error the update is aborted: Amari's store
  changes only in `commit`.
- **Tracking.** The frontend tracks against its own copy of the map, which it receives after the update. A decision cannot
  change the map under a running pose optimisation.
- **Visibility.** MonoGS keeps a flag per row and keyframe for keyframe selection. It is recomputed after a change.
- **Replay.** Keyframes that have lost more than 5 % of what they showed to the archive are left out of MonoGS's random
  replay until it returns. Otherwise the optimiser fills the gap with the wrong Gaussians.

Optimiser state (Adam moments) of archived Gaussians is not kept; it restarts at zero, as for new Gaussians.

## The harness

`harness.py` runs MonoGS's own `FrontEnd.run` and `BackEnd.run` in one process and delivers messages synchronously. Upstream's
two processes interleave by timing, so a variant that is faster would receive more mapping iterations. Differences from
upstream, the same for every variant:

- Mapping runs a fixed number of iterations per keyframe (50; upstream's single-threaded default is 150).
- Three camera helpers use closed forms instead of inverting 4 x 4 matrices on the GPU (`fast_camera.py`). They agree with
  upstream to rounding (tested) and halve the time per frame under WSL2.

**Only this harness is supported.** The adapter has not been run with upstream's two-process `slam.py` or its GUI.

## Using the policy without MonoGS

`crates/amari-bench` has a mock frontend (`mock.rs`) and synthetic rooms (`world.rs`):

```bash
cargo test --workspace --exclude amari-bridge
cargo run --release -p amari-bench policies
cargo run --release -p amari-bench replay run.session
```
