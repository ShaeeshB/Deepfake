# A Comparative Evaluation of a Frozen-Backbone Fusion Detector Against Published AI-Generated Video Detectors

*Draft. Companion to `docs/paper.md`. Figures for other methods are copied from the cited papers' own tables and were not re-run. Our figures come from `docs/paper.md`.*

## Abstract

We place our detector (calibrated fusion of frozen CLIP ViT-L/14 tools, evaluated under generator and real-source shift) next to four published lines of work: DeMamba on GenVideo, the GenVidBench baselines, AIGVDet and DIVID. Their numbers use different training sets, test sets and metrics, so we group them by protocol and do not rank across groups. Our fusion reaches 0.996 AUC and 96.5 % balanced accuracy under leave-one-generator-out (LOGO), and 0.981 AUC / 86.4 % with four generators held out together. Published detectors score roughly 55-94 % accuracy on unseen generators in their own protocols, and DeMamba reaches F1 0.90 in a many-to-many setting. The main difference is what is measured: we also report false-positive rates on unseen real sources (6.6 % pooled, 57 % for one unseen stock source), which none of the compared papers report.

## 1. Compared work

| Work | Core idea | Train data | Test protocol | Metrics |
|---|---|---|---|---|
| DeMamba (GenVideo) | Mamba spatio-temporal module on CLIP / X-CLIP | 1.21 M real + 1.05 M fake, 10 generators | many-to-many; one-to-many; OOD set | Recall, F1, AP |
| GenVidBench | 6.78 M clips, 11 generators | Pair 1: Pika, VideoCrafter2, ModelScope, T2V-Zero | Pair 2: MuseV, SVD, CogVideo, Mora, Sora, Kling, HD | Top-1 accuracy |
| AIGVDet | RGB + optical-flow streams | 550 Moonvalley fakes + 550 real | 8 T2V, 3 I2V generators | Accuracy, AUC |
| DIVID | diffusion reconstruction error + RGB | SVD videos | SVD; OOD Gen-2, Pika, Sora | Accuracy, AP |
| Ours | 7 tools, frozen CLIP, logistic fusion | 16-17 generators, 9 real sources | LOGO; 4 held out; external; leave-one-real-source-out | AUC, bal. acc, FPR, ECE |

## 2. Reported performance of published detectors

**Table 1. DeMamba paper, many-to-many (train on all 10 GenVideo generators; averages).**

| Detector | Recall | F1 | AP |
|---|---|---|---|
| F3Net | 0.8188 | 0.8024 | 0.8873 |
| NPR | 0.8408 | 0.7164 | 0.8245 |
| STIL | 0.8222 | 0.7823 | 0.8712 |
| VideoMAE-B | 0.8750 | 0.8955 | 0.9454 |
| MINTIME-CLIP-B | 0.8762 | 0.8231 | 0.9155 |
| FTCN-CLIP-B | 0.8618 | 0.8755 | 0.9221 |
| TALL | 0.8852 | 0.7419 | 0.8791 |
| CLIP-B, frozen | 0.8174 | 0.2157 | 0.4483 |
| CLIP-B, fine-tuned | 0.9057 | 0.7631 | 0.9152 |
| DeMamba-CLIP-B, fine-tuned | 0.9158 | 0.8919 | 0.9345 |
| XCLIP-B, fine-tuned | 0.8441 | 0.7662 | 0.8677 |
| DeMamba-XCLIP, frozen | 0.8359 | 0.6477 | 0.7638 |
| **DeMamba-XCLIP, fine-tuned** | **0.9392** | **0.9020** | **0.9710** |

**Table 2. DeMamba paper, one-to-many (train on one generator, test on the rest; averages).** DeMamba-XCLIP-FT, recall / F1 / AP: 0.7572 / 0.7263 / 0.8166 (first block; its training generator was illegible in our source), 0.8098 / 0.7873 / 0.8943 (trained on SEINE), 0.7382 / 0.6713 / 0.7382 (trained on OpenSora). Best baselines in the same blocks: XCLIP-B-FT 0.6096 / 0.6579 / 0.7831 and 0.7201 / 0.7898 / 0.8880; MINTIME-CLIP-B 0.6889 / 0.7269 / 0.8286. Per-generator columns were not read.

**Table 3. GenVidBench, train on Pair 1, test on Pair 2 (accuracy %).**

| Method | MuseV | SVD | CogV | Mora | Sora | Kling | HD | Top-1 |
|---|---|---|---|---|---|---|---|---|
| I3D | 32.72 | 12.04 | 76.44 | 72.30 | 41.18 | 46.22 | 95.04 | 60.21 |
| SlowFast | 87.14 | 29.80 | 93.07 | 55.23 | 23.53 | 58.33 | 96.61 | 70.06 |
| TSM | 95.94 | 73.16 | 36.44 | 91.72 | 33.34 | 71.60 | 96.30 | 73.88 |
| TimeSformer | 69.94 | 29.13 | 67.82 | 98.47 | 64.71 | 65.91 | 72.47 | 71.53 |
| VideoSwin | 90.24 | 27.72 | 91.64 | 88.14 | 19.60 | 50.76 | 99.10 | 80.39 |
| MViTv2-S | 77.08 | 44.89 | 99.91 | 76.77 | 61.36 | 31.37 | 86.98 | 80.45 |
| DeMamba | 85.04 | 48.81 | 98.66 | 90.23 | 1.96 | 33.71 | 99.86 | 85.47 |

The Top-1 column is as reported; it is not the plain mean of the seven columns. In the same paper VideoSwin-Tiny scores 97-99.96 % on a generator it was trained on and 41-87 % on others.

**Table 4. AIGVDet vs a retrained image baseline (Wang et al.); accuracy % / AUC %; trained on Moonvalley only.**

| Test generator | Wang | AIGVDet |
|---|---|---|
| Moonvalley | 99.3 / 100 | 95.1 / 100 |
| VideoCraft | 75.7 / 92.3 | 91.3 / 97.0 |
| Pika | 68.9 / 89.5 | 89.5 / 95.5 |
| NeverEnds | 81.7 / 95.5 | 89.5 / 95.7 |
| Emu | 97.3 / 99.7 | 94.1 / 99.3 |
| VideoPoet | 76.7 / 95.6 | 93.8 / 97.7 |
| Hotshot | 56.0 / 81.5 | 93.3 / 98.0 |
| Sora | 55.2 / 89.0 | 82.3 / 92.1 |
| **T2V average** | 76.4 / 92.9 | **91.1 / 96.9** |
| **I2V average (3 generators)** | 79.8 / 93.5 | **89.7 / 96.1** |

**Table 5. DIVID, accuracy %.** In-domain (SVD): RGB CNN 90.16; DIRE 92.74; DIVID (DIRE only) 93.68; DIVID (DIRE + RGB) 91.33 (AP 98.20). Out-of-domain, Gen-2 / Pika / Sora / last column: RGB CNN+LSTM 67.76 / 84.11 / 60.80 / 70.89; DIRE 50.93 / 60.75 / 54.77 / 55.48; DIVID (DIRE + RGB) 66.82 / 86.92 / 61.01 / 71.58. The source's last column is ambiguous (total or average).

## 3. Our results, same format

**Table 6. Ours (from `docs/paper.md`).**

| Setting | AUC | Balanced acc | Other |
|---|---|---|---|
| LOGO, 16 generators, 3 seeds, fusion | 0.996 | 96.5 ± 0.1 % | ECE 0.037; 14 of 16 generators 96.9-99.3 %; Latte 69.9 % |
| LOGO, best single tool (ml_head) | 0.979 | 95.2 % | ECE 0.034 |
| Sora 2, Veo 3, Latte, Wan 2 held out together | 0.981 | 86.4 ± 0.5 % | FPR on 8 new real sources 6.6 % |
| Same split, recall per generator | | | Veo 3 99.7, Wan 2 94.1, Sora 2 91.4, Latte 41.3 % |
| External GenVidBench fakes, never trained on | | | ModelScope 99.8, Mora 98.4, Sora (2024) 90.2, Kling 86.5 % recall |
| 12 benign perturbations | 0.985-0.995 | | mean fake / real recall 87.5 / 97.9 % |
| White-box PGD, 2/255, direct input | | | 0 % of fakes flagged |
| Unseen real source, FPR | | | Pexels 53.1, Mixkit 56.5, DAVIS 28.9, SSv2 16.0, others ≤ 6.1 % |

## 4. Side-by-side, closest protocols

**Table 7. Unseen-generator performance. Read with Section 5: protocols and metrics differ.**

| Method | Protocol | Unseen-generator result |
|---|---|---|
| DeMamba-XCLIP-FT | many-to-many, GenVideo | recall 0.939, F1 0.902, AP 0.971 |
| AIGVDet | train Moonvalley, 8 T2V generators | acc 91.1 %, AUC 0.969 (Sora 82.3 %) |
| DIVID | train SVD, 3 OOD generators | acc 71.6 % (Sora 61.0 %) |
| DeMamba | GenVidBench Pair 1 to Pair 2 | acc 85.5 % (Sora 2.0 %, Kling 33.7 %) |
| MViTv2-S | same | acc 80.5 % |
| **Ours, fusion** | LOGO, 16 folds | AUC 0.996, bal. acc 96.5 % |
| **Ours, fusion** | 4 generators held out | AUC 0.981, bal. acc 86.4 % |
| **Ours, fusion** | GenVidBench fakes, unseen | recall 86.5-99.8 % (Sora 90.2, Kling 86.5) |

**Table 8. What each paper reports.**

| Item | DeMamba | GenVidBench | AIGVDet | DIVID | Ours |
|---|---|---|---|---|---|
| Per-generator unseen results | yes | yes | yes | yes | yes, with CIs |
| Seeds / intervals | no | no | no | no | 3 seeds, bootstrap |
| FPR on unseen real sources | no | no | no | no | yes |
| Shortcut baselines | no | no | no | no | yes |
| Calibration (ECE) | no | no | no | no | yes |
| Adversarial test | no | no | no | no | yes |

## 5. Why the numbers are not directly comparable

1. **Training data.** DeMamba trains on 2.3 M clips; AIGVDet on 1,100; DIVID on SVD only; GenVidBench baselines on four generators; we train on 16-17 generators plus nine real sources.
2. **Metric.** Recall, F1, AP, accuracy, AUC and balanced accuracy answer different questions. Only AUC is shared (AIGVDet 0.969 T2V average; ours 0.981-0.996).
3. **Test set.** Real clips differ: AIGVDet tests on GOT, DIVID on YouTube, ours on GenVideo reals plus eight other sources. Our 96.5 % is LOGO, not a single held-out set.
4. **Class balance.** Our held-out sets are unbalanced, so we use balanced accuracy; GenVidBench Top-1 and AIGVDet accuracy are plain accuracy.
5. **Backbone use.** Our tools use frozen CLIP features; DeMamba's best rows fine-tune the backbone, and its frozen variants score lower (F1 0.65 for DeMamba-XCLIP frozen; 0.22 for frozen CLIP-B).
6. **External check.** Our recall on GenVidBench fakes (86.5-99.8 %) is not GenVidBench's Top-1: it has no real clips, and our training differs from Pair 1.

A fair head-to-head needs the same train and test lists. `docs/comparison/` should be extended with re-runs of the public baselines on our splits (`lists/`) before any ranking is claimed.

## 6. Discussion

**Generator shift.** Across papers the pattern is the same: accuracy on a seen generator is near 99 %, and on unseen ones it drops by 10-60 points (VideoSwin 99.96 to 41-87 % on GenVidBench; DIVID 93.7 in-domain, 71.6 out-of-domain). Sora is the hardest unseen generator for AIGVDet (82.3 %), DIVID (61.0 %) and several GenVidBench baselines (1.96-64.7 %). Ours is 91.4 % (Sora 2) and 90.2 % (Sora 2024) on separate protocols, so frozen CLIP features with fusion hold up there. Our weak spot is Latte (41.3 % recall when held out with three others; 69.9 % under LOGO).

**Frozen versus fine-tuned.** DeMamba's own ablation shows frozen CLIP-B at F1 0.22 and fine-tuned at 0.76, which at first sight contradicts our use of frozen features. The difference is the head: UnivFD-style linear probes, multi-layer CLS features and fusion recover most of the gap without fine-tuning, and our own last-4-blocks fine-tune gave no balanced-accuracy gain (82.6 % against 83.9 % frozen).

**The real class.** None of the compared papers measure false alarms on real footage from sources outside training. In our data this is the dominant failure: one unseen stock source is flagged 53-57 % of the time at the fixed threshold, and per-domain conformal calibration with 20 known-real clips brings every unseen source to 4.2-5.2 %, at a recall cost of up to 54 points. Published accuracy figures may hide the same effect.

**Robustness.** Only our paper tests a white-box attacker: 2/255 PGD flips every verdict on direct input. We do not claim an advantage over the other methods here; they have not been tested the same way.

## 7. Limitations of this comparison

- Other methods' numbers were read from arXiv renderings of DeMamba (2405.19707), GenVidBench (2501.11340), DIVID (2406.09601) and AIGVDet (2403.16638). One DeMamba block lacked its training-generator label and two tables had ambiguous last columns (flagged above). Check every number against the PDFs before submission.
- DeMamba's per-generator columns and OOD-set results were not read; only averages are quoted.
- The papers were not re-run, so preprocessing and thresholds are uncontrolled.
- UnivFD (2302.10174) reports only gains (+15.07 mAP, +25.90 % accuracy over prior art on unseen generators), so it is cited but not tabulated.
- 2026 work (DF26, CCDF, in-the-wild studies) reports large drops on real-world content; not read in detail, not tabulated.
- Our results come from `docs/paper.md`; several are single runs on small samples, as stated there.

## 8. Conclusion

On unseen generators, our fusion of frozen CLIP tools is in the same range as or above the published detectors in each paper's own protocol (AUC 0.981-0.996 against AIGVDet's 0.969; balanced accuracy 86.4-96.5 % against 71.6-91.1 % for DIVID, AIGVDet and the GenVidBench baselines), with no backbone fine-tuning. This is suggestive, not a ranking. The clearer contribution is the evaluation: false-positive rates on held-out real sources, calibration, shortcut baselines and an adversarial test, none of which the compared papers report.

## References

Chen et al. 2024, DeMamba, arXiv:2405.19707. Ni et al., GenVidBench, arXiv:2501.11340. Liu et al. 2024, Turns Out I'm Not Real (DIVID), arXiv:2406.09601. Bai et al. 2024, AI-Generated Video Detection via Spatio-Temporal Anomaly Learning (AIGVDet), arXiv:2403.16638. Ojha et al. 2023, Universal Fake Image Detectors, arXiv:2302.10174. Ours: `docs/paper.md`.
