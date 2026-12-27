Sequence `rgbd_dataset_freiburg1_desk`, 592 frames, 50 mapping iterations per keyframe, NVIDIA GeForce RTX 3070 Ti Laptop GPU, source 8b70f3cba0b1dca4.

Mean ± standard deviation over seeds. Rendering uses the active map alone.

| Budget | Variant | Seeds | ATE cm | RPE cm | RPE deg | PSNR dB | LPIPS | DSSIM | Depth L1 cm | Gaussians, end | Peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none | baseline | 3 | 1.42 ± 0.01 | 0.81 ± 0.00 | 0.52 ± 0.00 | 18.43 ± 0.05 | 0.347 ± 0.006 | 0.153 ± 0.002 | 4.61 ± 0.06 | 30348 | 38767 |
| 3000 | significance | 3 | 1.71 ± 0.10 | 0.82 ± 0.00 | 0.52 ± 0.00 | 14.70 ± 0.34 | 0.512 ± 0.010 | 0.199 ± 0.008 | 6.92 ± 0.99 | 2700 | 21371 |
| 3000 | amari | 3 | 1.74 ± 0.21 | 0.85 ± 0.05 | 0.54 ± 0.02 | 14.28 ± 0.38 | 0.524 ± 0.003 | 0.213 ± 0.002 | 10.56 ± 0.29 | 2759 | 21370 |

Paired difference to `significance` at the same budget and seed. In brackets: seeds in which the variant is better.

| Budget | Variant | ATE cm | RPE cm | RPE deg | PSNR dB | LPIPS | DSSIM | Depth L1 cm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3000 | amari | +0.02 (2/3) | +0.04 (0/3) | +0.01 (1/3) | -0.42 (1/3) | +0.011 (0/3) | +0.014 (0/3) | +3.64 (0/3) |

What the policy did, mean per run.

| Budget | Variant | Evict | Archive | Retrieve | Merge | Refine | Uncertified | Guarded updates | Archive KB | PSNR with archive | Seconds per update | Update share of run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3000 | significance | 207193 | 0 | 0 | 0 | 0 | 0 | 0% | 0 | - | 0.57 | 3.0% |
| 3000 | amari | 178020 | 121 | 105 | 35915 | 3210 | 36298 | 52% | 900 | 14.46 ± 0.37 | 0.66 | 3.5% |
