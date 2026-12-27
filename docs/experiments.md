# Experiments

**Preliminary: 27 of 42 planned runs, one to three seeds per row, one sequence.** Final tables will replace these.

## Protocol

- TUM RGB-D `fr1_desk`, first 200 frames, 50 mapping iterations per keyframe (upstream: 150), no final colour refinement.
- RTX 3070 Ti Laptop GPU, single-process harness (see [integration.md](integration.md)), the same for every variant.
- The budget applies to the Gaussians in the optimised map. Variants prune to 90 % of it.
- Source fingerprint `8b70f3cba0b1dca4`, stored in every result file.

## Results so far

Mean ± standard deviation over seeds. ATE is the RMSE after alignment.

| Budget | Variant | Seeds | ATE cm | PSNR dB | LPIPS | Depth L1 cm | Gaussians, end |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none | MonoGS | 3 | 1.57 ± 0.13 | 19.27 ± 0.10 | 0.305 | 4.41 | 27533 |
| 3000 | opacity pruning | 2 | 1.71 ± 0.14 | 14.57 ± 0.24 | 0.579 | 9.89 | 2700 |
| 3000 | significance pruning | 2 | 1.73 ± 0.01 | 17.87 ± 0.72 | 0.475 | 6.25 | 2700 |
| 3000 | hierarchy without FIM | 2 | 1.73 ± 0.03 | 18.78 ± 0.22 | 0.433 | 5.91 | 2700 |
| 3000 | Amari | 2 | 1.63 ± 0.11 | 18.34 ± 0.50 | 0.433 | 6.51 | 2760 |
| 3000 | Amari, average direction | 2 | 1.63 ± 0.02 | 18.40 ± 0.15 | 0.421 | 6.43 | 2760 |
| 3000 | Amari, no archive | 2 | 1.69 ± 0.00 | 18.46 ± 0.51 | 0.417 | 6.74 | 2760 |
| 3000 | Amari, no consolidation | 2 | 1.58 ± 0.07 | 16.75 ± 1.02 | 0.452 | 7.59 | 2760 |
| 3000 | Amari, no feedback | 2 | 1.75 ± 0.13 | 18.51 ± 0.19 | 0.419 | 6.48 | 2760 |
| 3000 | information only | 2 | 1.59 ± 0.09 | 17.58 ± 0.10 | 0.454 | 7.31 | 2700 |
| 10000 | opacity pruning | 2 | 1.52 ± 0.11 | 18.88 ± 1.68 | 0.410 | 5.41 | 9000 |
| 10000 | significance pruning | 2 | 1.49 ± 0.03 | 19.04 ± 0.03 | 0.347 | 4.45 | 9000 |
| 10000 | hierarchy without FIM | 1 | 1.47 | 19.21 | 0.327 | 5.18 | 9000 |
| 10000 | Amari | 1 | 1.50 | 18.68 | 0.345 | 5.06 | 9200 |

## What can be said

- MonoGS alone varies between 1.47 and 1.72 cm across seeds. The differences in ATE between policies are of that size or
  smaller. **No advantage in localisation is shown.**
- The hierarchy without FIM renders at least as well as Amari. No benefit of the FIM for rendering is visible.
- Opacity pruning clearly renders worst at 3000.
- The ablations do not separate from Amari in ATE with two seeds.

## Limitations

- One sequence, partial length, few seeds. **The ATE values are not comparable with published full-sequence results.**
- The budget limits the final map. Peak size is about 21000 Gaussians in every budgeted variant, because MonoGS creates its
  initial map before the first update.
- Budgets are not exactly equal: Amari ends 2 % larger because it refines after pruning. Variants with a hierarchy also keep
  an archive of about 0.7 to 1.2 MB in host memory.
- Depth error is measured against the sensor's depth.
- Update timings are inflated by parallel runs and are not reported.
- The feedback rule was changed after a pilot on this sequence (seed 0, budget 10000) showed it staying in its guarded mode
  for 92 % of the updates. The change was based on that share, not on ATE.
- Replica has not been run.
