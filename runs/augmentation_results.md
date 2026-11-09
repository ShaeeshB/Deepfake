# Recompression augmentation: results (2026-11-09)

Augmented training finished. The earlier attempt was OOM-killed; the training rows are now streamed, peak RAM 7.7 GB.
The deployed model `models/system2.joblib` is now the augmented one. The old model is kept as `models/system2_noaug.joblib`.

## Four generators held out (Sora 2, Veo 3, Latte, Wan 2), 3 seeds

| | Before | After |
|---|---|---|
| Fusion AUC | 0.991 | 0.991 |
| Fusion balanced acc | 89.8 % | **90.8 %** |
| Sora 2 recall | 84.8 % | **91.4 %** |
| Latte recall | 58.4 % | **62.2 %** |
| False alarms on reals | 0.86 % | 1.04 % |

## Robustness (fake recall, 50 fake + 50 real clips)

| Perturbation | Before | After |
|---|---|---|
| clean | 88 % | 88 % |
| H.264 CRF 35 | 46 % | **72 %** |
| double compression | 52 % | **74 %** |
| crop 80 % | 72 % | **82 %** |
| resize 0.5× | 82 % | 88 % |
| noise (not trained on) | 92 % | **78 %** ↓ |

Real-clip recall falls slightly under resize and blur (98 → 92 % and 96 → 92 %). One clip is 2 points at n = 50.

## Leave-one-generator-out (15 generators, macro average): no net change

| | Before | After |
|---|---|---|
| Fusion AUC | 0.998 | 0.998 |
| Fusion balanced acc | 97.3 % | 97.2 % |
| Sora 2 balanced acc | 95.0 % | **97.4 %** |
| Latte balanced acc | 80.3 % | 79.2 % |
| Real recall (mean) | 98.4 % | 98.1 % |

The Latte gain on the four-generator split does **not** hold under this protocol, so augmentation does not fix Latte.
The gain is in compression robustness and Sora 2, at a cost of about 0.3 points of real-clip recall.
