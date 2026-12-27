# Related work and what is left to claim

Sources read in full text or abstract in December 2026. This is not a systematic review.

| Idea in Amari | Already done by | Consequence |
| --- | --- | --- |
| Pose information of a Gaussian map | [InRaST](https://arxiv.org/abs/2612.10725) reduces exact pose Jacobians to the normal equations inside the rasterizer, for tracking | The pose FIM is not a contribution. InRaST's kernel would replace Amari's transport model with exact Jacobians. |
| Fisher information for pruning Gaussians | [PUP 3D-GS](https://arxiv.org/abs/2406.10219): sensitivity of the reconstruction error to a Gaussian's own parameters, for finished models | Different matrix: information about the Gaussian, not about the camera. |
| Fisher information and localisation in Gaussian SLAM | [AG-SLAM](https://arxiv.org/abs/2410.17422) uses it to plan paths | Chooses views, not map content. |
| Keeping what the pose needs | [Map Point Selection for Visual SLAM](https://arxiv.org/abs/2306.12901) and the max-logDet [feature selection](https://arxiv.org/abs/1905.07807) literature, for sparse points | The principle is established. There, observations of points are separate; blended Gaussians share pixels. |
| Merging in voxels | [MemGS](https://arxiv.org/abs/2509.13536) merges similar Gaussians per voxel in a SLAM backend | Consolidation is not a contribution. Amari's is reversible and has a criterion without a free threshold. |
| Active map on the GPU, history on the CPU | [AgriGS-SLAM](https://arxiv.org/abs/2510.26358) offloads least recently used splats by voxel | The archive is not a contribution. |
| Sparse voxel hierarchy | [GigaSLAM](https://arxiv.org/abs/2503.08071), GS-LIVO | The hierarchy is not a contribution. |
| Visibility pruning | [MonoGS](https://arxiv.org/abs/2312.06741) itself | Used as is. |

**On MGS-SLAM.** The project specification cites [MGS-SLAM](https://arxiv.org/abs/2405.06241) for significance-guided pruning.
Its text describes a gradient threshold and an opacity threshold of 0.65 and no significance score. The `significance`
baseline here ranks by rendered contribution, which is closer to LightGaussian. It is not a reimplementation of MGS-SLAM.

## The candidate contribution

1. **Attribution**: the exact share of every Gaussian in a view's pose information, occlusion included, from twelve backward
   passes of an unmodified rasterizer.
2. **A certificate for sets**: `F - 2A(S)` bounds what is left after removing any set, with overlap and after marginalising
   exposure, at the cost of one 8 x 8 sum per view.
3. **A budgeted retention policy** built on both, tested against significance pruning at equal budget.

No equivalent turned up in the search above. Whether it improves localisation is an experimental question; see
[experiments.md](experiments.md).
