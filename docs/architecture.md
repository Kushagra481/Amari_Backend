# Architecture

## MonoGS as it is

Analysis of [MonoGS](https://github.com/muskie82/MonoGS) at commit `6c9254c` and its rasterizer
[diff-gaussian-rasterization-w-pose](https://github.com/rmurai0610/diff-gaussian-rasterization-w-pose) at `43e21bf`.

### Data model

`GaussianModel` (`gaussian_splatting/scene/gaussian_model.py`) holds one row per Gaussian:

| Tensor | Shape | Activation | Where |
| --- | --- | --- | --- |
| `_xyz` | N x 3 | none | GPU, optimised |
| `_scaling` | N x 3 | `exp` | GPU, optimised |
| `_rotation` | N x 4, (w, x, y, z) | normalise | GPU, optimised |
| `_opacity` | N x 1 | sigmoid | GPU, optimised |
| `_features_dc`, `_features_rest` | N x 1 x 3, N x K x 3 | spherical harmonics, degree 0 by default | GPU, optimised |
| `unique_kfIDs`, `n_obs` | N | creating keyframe, window observations | CPU |

**There are no stable identities.** Rows shift in `prune_points` and are appended in `densification_postfix`. All
changes of the row count go through these two methods, which makes them the place to attach identities.

### Tracking

- Poses are world-to-camera. `update_pose` (`utils/pose_utils.py`) applies `T <- exp([rho, theta]) T`: a **left**
  perturbation, translation first.
- `FrontEnd.tracking` starts at the previous pose and runs up to 100 Adam steps on the pose and two exposure
  parameters `a`, `b`, with the map fixed.
- The residual (`utils/slam_utils.py`) is a mean L1 loss: `O |e^a I + b - I*|` over pixels with an image gradient, plus,
  for RGB-D, `|D - D*|` where opacity `O > 0.95`, weighted 0.9 to 0.1. There is no feature extraction or matching.
- The rasterizer returns gradients of a scalar with respect to the pose (`backward.cu`), not per-pixel Jacobians.

### Keyframes and mapping

- A frame becomes a keyframe by covisibility (IoU of `n_touched > 0`) and translation relative to the median depth. The
  window holds 8 (`add_to_window`).
- `BackEnd.map` optimises the Gaussians over the window plus two random past keyframes per iteration, and the poses of
  the three newest keyframes.
- Each keyframe back-projects a random 1/128 of its pixels (`extend_from_pcd_seq`) whether or not the surface is
  mapped already, about 2000 Gaussians for a VGA frame.

### Existing pruning

1. `densify_and_prune` drops Gaussians with opacity below 0.7 or an excessive size, every 150 mapping iterations.
2. `BackEnd.map(prune=True)` drops recent Gaussians seen by three or fewer window keyframes. **It takes effect only for
   monocular input** (`if to_prune is not None and self.monocular`). In RGB-D mode the mask is computed and discarded.

Neither has a memory limit, and neither looks at what the pose estimate depends on.

### Two details that shape the integration

- `map(prune=True)` returns before the optimiser step.
- Random replay renders old keyframes. If the map no longer contains what they show, the optimiser stretches the
  remaining Gaussians over the gap.

## Amari

```
MonoGS (Python, CUDA)                       Amari (Rust)
---------------------------------           ------------------------------------------
frontend: tracking (untouched)
backend:  mapping (untouched)
   | keyframe mapped
   |-- ids, positions, opacities -------->  amari-memory   sparse voxel pyramid, archive
   |-- rendered image, depth, target ---->  amari-fim      F_p per pixel
   |   <--------------------- F_p --------
   |  12 backward passes of the rasterizer
   |-- A_i per Gaussian ----------------->  amari-policy   views, certificates, feedback
   |-- parameters of the ids in plan ---->
   |   <--- remove, insert, refine -------
   |  apply, new map version ------------>  commit
   v
frontend receives the map
```

| Crate | Content |
| --- | --- |
| `amari-core` | Gaussians, poses, cameras, observations |
| `amari-fim` | Jacobians, per-pixel information, observability, removal bounds |
| `amari-memory` | Hierarchy, archive, moment-matched merging |
| `amari-policy` | Reference views, decisions, feedback, session recording |
| `amari-bridge` | Python module `amari` (PyO3) |
| `amari-bench` | Synthetic worlds, mock frontend, session replay |

Differences from the layout first proposed: retention, eviction, allocation and refinement are one procedure over shared
state and therefore live in `manager.rs` and not in a file each. There is no separate transport module because the bridge
is a function call.

### Storage: why not OpenVDB

OpenVDB stores one value per voxel in a tree of fixed depth with wide nodes, and is fast for dense runs of neighbouring
voxels. A Gaussian map is a sparse set of points with identities: a cell holds any number of them, they move during
optimisation, and queries are "all archived Gaussians in this frustum". A VDB leaf would need an indirection to a list
for every voxel, which leaves the tree and none of its benefits. An octree of pointers has the right semantics but a
fixed root extent. Amari uses hashed cells with implicit parents (`cell >> 1`): unbounded extent, cheap moves, and
hierarchical culling through aggregated counts.

### States and ownership

| State | Parameters are in | Reached by | Leaves by |
| --- | --- | --- | --- |
| Active | MonoGS | insertion | archive, merge, evict |
| Consolidated | MonoGS; originals in the archive | merge | split, archive, evict |
| Historical | archive | leaving every window view | retrieval |
| Replaced | archive, behind a consolidated Gaussian | merge | split, or with its stand-in |
| Discarded | nowhere | evict, archive budget | - |

A Gaussian's parameters are in exactly one place. For active Gaussians Amari keeps identity and position only.

**Information loss is explicit.** It happens on eviction, when MonoGS prunes a stand-in, and when the archive exceeds its
own budget: originals of consolidated Gaussians go first, then the oldest historical ones. `Report.discarded` counts all.
