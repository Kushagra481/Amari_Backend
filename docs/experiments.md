# Experiments

42 runs on one sequence, three seeds each. All raw results and the full tables, including RPE, DSSIM and what each policy did,
are in [results/desk200](../results/desk200/README.md). Full-length runs are in progress and will be added.

## Protocol

- TUM RGB-D `fr1_desk`, first 200 frames, 50 mapping iterations per keyframe (upstream: 150), no final colour refinement.
- RTX 3070 Ti Laptop GPU, single-process harness (see [integration.md](integration.md)), the same for every variant.
- The budget applies to the Gaussians in the optimised map. Variants prune to 90 % of it.
- Source fingerprint `8b70f3cba0b1dca4`, identical in all result files.

## Results

Mean ± standard deviation over three seeds. ATE is the RMSE after alignment.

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

1. **No localisation advantage is established.** At 3000 Gaussians Amari has the lower ATE in all three seeds against both
   significance pruning and the hierarchy without FIM, but the intervals include zero. At 10000 its mean is slightly worse.
2. **The map can shrink about tenfold at a small cost in tracking.** MonoGS has 1.57 cm with 27533 Gaussians, the budgeted
   variants 1.64 to 1.73 cm with about 2700. Rendering loses about 0.5 to 1.3 dB, or 4.5 dB with opacity pruning. This holds
   for simple policies too and is not specific to Amari.
3. **The FIM does not improve rendering.** The hierarchy without FIM has equal LPIPS and a higher mean PSNR.
4. **Feedback is worth a closer look.** Without it, ATE is about 0.11 cm higher in every seed. This is one of several ablations
   examined after the fact with three seeds, so it is a hypothesis for a new experiment, not a finding.
5. **Consolidation helps rendering, not tracking.** Without it PSNR drops by 1.7 dB while the ATE is not worse.

## Limitations

- One sequence, partial length, three seeds. **The ATE values are not comparable with published full-sequence results.**
- The budget limits the final map. Peak size is about 21000 Gaussians in every budgeted variant, because MonoGS creates its
  initial map before the first update.
- Budgets are not exactly equal: Amari ends 2 % larger because it refines after pruning. Variants with a hierarchy also keep
  an archive of about 0.7 to 1.2 MB in host memory.
- Depth error is measured against the sensor's depth.
- Runs shared the GPU, up to six at a time early on. The update timings in the result files are inflated.
- The feedback rule was changed after a pilot on this sequence (seed 0, budget 10000) showed it staying in its guarded mode
  for 92 % of the updates. The change was based on that share, not on ATE.
- Replica has not been run.
