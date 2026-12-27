# Experiments

51 runs on one sequence, three seeds each. **Summary: over the full sequence Amari does not track or render better than
significance pruning at the same budget, and its depth error is higher.** The full tables, including RPE, DSSIM and what each
policy did, are next to the raw results: [full sequence](../results/desk-full/README.md),
[first 200 frames with ablations](../results/desk200/README.md).

## Protocol

- TUM RGB-D `fr1_desk`, all 592 frames or the first 200, 50 mapping iterations per keyframe (upstream: 150), no final colour refinement.
- RTX 3070 Ti Laptop GPU, single-process harness (see [integration.md](integration.md)), the same for every variant.
- The budget applies to the Gaussians in the optimised map. Variants prune to 90 % of it.
- Source fingerprint `8b70f3cba0b1dca4`, identical in all result files.

## Full sequence

Mean ± standard deviation over three seeds. ATE is the RMSE after alignment, over all frames.

| Budget | Variant | ATE cm | PSNR dB | LPIPS | Depth L1 cm | Gaussians, end |
| --- | --- | --- | --- | --- | --- | --- |
| none | MonoGS | 1.42 ± 0.01 | 18.43 ± 0.05 | 0.347 | 4.61 | 30348 |
| 3000 | significance pruning | 1.71 ± 0.10 | 14.70 ± 0.34 | 0.512 | 6.92 | 2700 |
| 3000 | **Amari** | 1.74 ± 0.21 | 14.28 ± 0.38 | 0.524 | 10.56 | 2759 |

Paired differences with 95 % t-intervals: Amari - significance pruning +0.02 cm ATE (-0.26 to +0.31) and -0.42 dB PSNR
(-1.84 to +1.00). The depth error is higher in all three seeds, by 3.6 cm on average. ATE per seed: Amari 1.64, 1.98, 1.59;
significance pruning 1.66, 1.83, 1.66.

### Next to published systems

ATE on the full `fr1/desk` sequence. Only the first three rows were run here. The others come from papers with other hardware,
settings and evaluation details, so small differences between the two groups mean nothing.

| System | ATE cm | Source |
| --- | --- | --- |
| MonoGS, this harness | 1.42 | above |
| Significance pruning, about 2700 Gaussians | 1.71 | above |
| Amari, about 2760 Gaussians | 1.74 | above |
| MonoGS | 1.41, 1.50 | [InRaST](https://arxiv.org/abs/2612.10725), [MonoGS](https://arxiv.org/abs/2312.06741) |
| InRaST-3DGS | 1.42 to 1.46 | [InRaST](https://arxiv.org/abs/2612.10725) |
| FlashSLAM | 1.48 | [FlashSLAM](https://arxiv.org/abs/2412.00682) |
| ORB-SLAM2 | 1.60 | [SplaTAM](https://arxiv.org/abs/2312.02126) |
| GauS-SLAM | 1.76 | [InRaST](https://arxiv.org/abs/2612.10725) |
| InRaST | 1.82 | [InRaST](https://arxiv.org/abs/2612.10725) |
| SplaTAM | 1.89, 3.35 | [InRaST](https://arxiv.org/abs/2612.10725), [SplaTAM](https://arxiv.org/abs/2312.02126) |
| LoopSplat | 1.93 | [InRaST](https://arxiv.org/abs/2612.10725) |
| Point-SLAM | 4.34 | [SplaTAM](https://arxiv.org/abs/2312.02126) |

Unmodified MonoGS lands within the published range, so the harness and its 50 mapping iterations do not distort tracking
noticeably.

## First 200 frames, with ablations

Mean ± standard deviation over three seeds.

| Budget | Variant | ATE cm | PSNR dB | LPIPS | Depth L1 cm | Gaussians, end |
| --- | --- | --- | --- | --- | --- | --- |
| none | MonoGS | 1.57 ± 0.13 | 19.27 ± 0.10 | 0.305 | 4.41 | 27533 |
| 3000 | opacity pruning | 1.73 ± 0.10 | 14.76 ± 0.37 | 0.578 | 10.10 | 2700 |
| 3000 | significance pruning | 1.73 ± 0.01 | 18.01 ± 0.56 | 0.469 | 6.02 | 2700 |
| 3000 | hierarchy without FIM | 1.71 ± 0.04 | 18.76 ± 0.16 | 0.427 | 5.93 | 2700 |
| 3000 | **Amari** | 1.64 ± 0.08 | 18.37 ± 0.35 | 0.428 | 6.48 | 2760 |
| 10000 | opacity pruning | 1.53 ± 0.08 | 18.48 ± 1.38 | 0.410 | 5.45 | 9000 |
| 10000 | significance pruning | 1.48 ± 0.03 | 19.03 ± 0.03 | 0.344 | 4.70 | 9000 |
| 10000 | hierarchy without FIM | 1.49 ± 0.02 | 18.92 ± 0.50 | 0.329 | 5.02 | 9000 |
| 10000 | **Amari** | 1.53 ± 0.05 | 18.89 ± 0.40 | 0.352 | 4.92 | 9200 |

Ablations at a budget of 3000:

| Variant | ATE cm | PSNR dB | LPIPS | Depth L1 cm |
| --- | --- | --- | --- | --- |
| Amari | 1.64 ± 0.08 | 18.37 ± 0.35 | 0.428 | 6.48 |
| average instead of worst direction | 1.66 ± 0.05 | 18.50 ± 0.20 | 0.425 | 6.35 |
| no archive | 1.70 ± 0.03 | 18.30 ± 0.45 | 0.422 | 6.73 |
| no consolidation | 1.60 ± 0.06 | 16.67 ± 0.73 | 0.452 | 8.00 |
| no feedback | 1.75 ± 0.09 | 18.54 ± 0.15 | 0.421 | 6.56 |
| information only | 1.63 ± 0.09 | 17.46 ± 0.22 | 0.459 | 7.62 |

Paired differences in ATE, with 95 % t-intervals over three seeds:

| Budget | Comparison | Difference cm | Interval |
| --- | --- | --- | --- |
| 3000 | Amari - significance pruning | -0.09 | -0.32 to +0.14 |
| 3000 | Amari - hierarchy without FIM | -0.07 | -0.26 to +0.11 |
| 10000 | Amari - significance pruning | +0.05 | -0.14 to +0.23 |
| 10000 | Amari - hierarchy without FIM | +0.04 | -0.05 to +0.13 |
| 3000 | no feedback - Amari | +0.11 | +0.09 to +0.14 |

## Conclusions

1. **No localisation advantage.** On 200 frames at 3000 Gaussians Amari had the lower ATE in all three seeds, with an
   interval that included zero. Over the full sequence that lead is gone (+0.02 cm). At 10000 there was none.
2. **A tenfold smaller map cost more over the full sequence.** On 200 frames the budgeted variants lost up to 0.16 cm of
   ATE. Over the full sequence both tested policies lose about 0.3 cm (20 %) and about 4 dB of PSNR.
3. **The FIM does not improve rendering.** On 200 frames the hierarchy without FIM has equal LPIPS and a higher mean PSNR. Over
   the full sequence Amari's depth error is clearly higher than that of significance pruning. The cause has not been
   investigated.
4. **Feedback is a hypothesis, not a finding.** Without it, ATE was about 0.11 cm higher in every seed on 200 frames. This is
   one of several ablations examined after the fact and was not repeated on the full sequence.
5. **Consolidation helps rendering, not tracking.** Without it PSNR drops by 1.7 dB on 200 frames while the ATE is not worse.

## Limitations

- One sequence and three seeds. The ablations and the budget of 10000 were run on the first 200 frames only; those ATE values
  are not comparable with published full-sequence results.
- The hierarchy without FIM was not run on the full sequence.
- The published values for FlashSLAM and the 1.50 cm for MonoGS were read from summaries of the papers, not checked in the PDF.
- The budget limits the final map. Peak size is about 21000 Gaussians in every budgeted variant, because MonoGS creates its
  initial map before the first update.
- Budgets are not exactly equal: Amari ends 2 % larger because it refines after pruning. Variants with a hierarchy also keep
  an archive of about 0.7 to 1.2 MB in host memory.
- Depth error is measured against the sensor's depth.
- Runs shared the GPU, up to six at a time early on. The update timings in the result files are inflated.
- The feedback rule was changed after a pilot on this sequence (seed 0, budget 10000) showed it staying in its guarded mode
  for 92 % of the updates. The change was based on that share, not on ATE.
- Replica has not been run.
