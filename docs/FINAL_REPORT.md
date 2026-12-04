# Final Report: Agentic Detection of Fully AI-Generated Video

Project report, 4 December 2026: release v1.0, the post-release work on its limitations, and the stage 7–9 experiments
(supersedes the 10 November version). Companion documents:
[README.md](../README.md) (how to run and cite), [paper.md](paper.md) (paper draft). Raw numbers: `runs/*.json`; logs: `runs/logs/`.

## 1. Executive summary

We built the architecture from the project plan, scoped to **fully AI-generated video**, running entirely on local models
and a single 6 GB GPU: forensic tools, a calibrated fusion model that produces the verdict, a LangGraph agent with a local
LLM planner, retrieval (a forensic knowledge base and a case memory), a VLM inspector, and a cited report generator with a
guardrail. It ships as a Python package with a command line, an HTTP API, a Docker image, a Gradio demo and a released model.

**Accuracy against the 92 % target (deployed model, v1.0).**

| Protocol | AUC | Balanced accuracy | Target met? |
|---|---|---|---|
| Leave-one-generator-out, 16 generators, macro average, 3 seeds | **0.996** | **96.5 % ± 0.1** | **Yes** |
| Four generators held out together (Sora 2, Veo 3, Latte, Wan 2), 3 seeds | 0.981 | **86.4 % ± 0.5** | **No** |
| Held-out halves of eight non-GenVideo real sources | | false-positive rate **6.6 %** (stock / curated 18–23 %) | n/a |
| A real source never seen in training (each of eight left out in turn) | | false-positive rate 0.3–56.5 % | n/a |
| Fakes from a separate benchmark (GenVidBench), never trained on | | recall 86.5–99.8 % | n/a |

All are on held-out data at a fixed 0.5 threshold, with nothing tuned on held-out data. The split misses the target because of
**one generator, Latte** (41 % of its fakes caught); Veo 3, Wan 2 and Sora 2 are caught at 99.7, 94.1 and 91.4 %.

**What changed since the 9 November report.**
- Five more real sources (EPIC-KITCHENS, Charades, Mixkit, dashcam, DAVIS), eight in total. With seven others in training, a source
  never seen is flagged far less: Pexels 95.7 → 53.1 %, SSv2 24.5 → 16.0 %. Five of the eight stay at ≤ 6 % when left out.
- GenVidBench fakes as an external test (Kling, Mora, Sora) and ModelScope added to training (half; the other half external).
- Seed repeats and bootstrap intervals for leave-one-generator-out; leave-one-real-source-out over all eight sources.
- Per-domain conformal calibration (`deepfake calibrate`): 20 known-real clips bring a new domain's false-positive rate to ~5 %.
- First adversarial evaluation (white-box PGD), a face-swap scope check, and a partial fine-tune of the CLIP backbone.
- A hand-labelled, held-out test of report faithfulness, plus two new guardrail rules.
- Packaging: CLI, FastAPI job API, Docker image and CI, MIT licence, v1.0.0 release of the deployed model.

The cost of the broader real data is 1.8 points on the four-generator split (88.2 → 86.4 %), again almost all Latte.

**Work on the limitations after v1.0 (10 November).**
- **Whole video** (`--scan`): every 2 s window is scored; generated content starting at 6 s is caught in 58 of 60 splices
  (11.7 % with the first windows only), at 5 % false alarms on real clips (§4.14).
- **Production model** (`models/system2_full.joblib`, `--model`): trained on all 17 generators, 1,359 more stock clips and
  re-encoded copies of real footage. 99.3 % balanced accuracy on the GenVideo test split, GenVidBench recall 87.7–99.2 %, and half
  the re-encoding sensitivity of the same model without the re-encoded copies (+17 instead of +37 points, §4.15).
- **Adversarial defence** (`--purify`): stops an attacker who ignores it, not one who adapts to it; costs 7 points (§4.10).
- **Reports:** a third held-out sample shows 3.1 % of kept claims unfaithful (from 6.6 %), after a guardrail revision (§4.12).
- **VLM:** Qwen3-VL-4B is no better than chance (AUC 0.44); the inspector stays off (§4.12).
- **Default policy** is now the scripted agent (as accurate as the LLM planner, ~100× faster).

**Experiments after 10 November (stages 7–9, one seed each).**
- **Augmentation does not fix unseen real sources.** Style augmentation, style plus re-encoded real footage, and adversarial
  copies were each compared with the v1.0 recipe retrained on the same data. None lowered false alarms on every unseen source,
  and each cost 2.5–9 points of Latte recall. None was adopted (§4.16).
- **More real data did help.** With the fourth real batch in training, an unseen Pexels is flagged 32.6 % instead of 53.1 %,
  and an unseen DAVIS 18.4 % instead of 28.9 % (§4.16).
- **Adversarial training** on 400 attacked clips does not stop the white-box attack on direct input. Attacked files delivered as
  H.264 are now caught (97.5 % at 8/255, from 17.5 %), but the attack does not optimise through the codec (§4.16).
- **Framing.** Low resolution and social-media vertical framing raise false alarms on real footage (96p: 8 → 47 %;
  blurred-background vertical: 8 → 23 %). Cropping and pillarboxing do not (§4.17).
- **Structured report claims.** The LLM now selects findings and code writes the sentences. On a fourth held-out sample, 0 of 92
  kept claims are unfaithful (§4.12).

**Honest one-paragraph assessment.** Frozen CLIP features detect fully generated video well across generators, but much of what
they learn is "looks like the training reals", not "was captured by a camera". Real-video diversity is what moves this, and
polished footage (stock, curated) remains the boundary the detector is least sure about. On the split, fusion beats every single
tool (AUC 0.981 against 0.970 for the best-ranking tool; 86.4 % against 85.4 % for the best-thresholded one). The agentic layers
work but earn little: the LLM planner matches a hand-written rule policy at ~100× the time, retrieval only feeds the report, and
the VLM did not validate (inverted AUC 0.14; a larger VLM is at chance). The detector is not adversarially robust: input
purification only stops an attacker who ignores it, and adversarial training on 400 clips leaves the direct attack fully
effective. Augmentation did not reduce false alarms on unseen real sources; more real data did. With structured claims, none of
92 kept report claims on a fresh sample was unfaithful, at the price of findings that only restate tool scores.

## 2. What was asked, and what was delivered

| Request | Delivered |
|---|---|
| Full README | [README.md](../README.md), rewritten for the final system and results |
| "Build the entire system" | All architecture components implemented and evaluated (§3), except the items in §6 |
| Final accuracy of at least 92 % | Met under leave-one-generator-out (96.5 %); **not** met on the four-generator split (86.4 %) |
| Install CUDA and use the GPU | User-space CUDA 13.4 toolkit; llama.cpp rebuilt with CUDA; LLM and VLM on the GPU |
| Improve the system | Multi-layer CLIP tools, second window, recompression and noise augmentation, eight real sources (§4.4) |
| "Fix everything missing" (9 November) | Real-source diversity and leave-one-source-out (§4.5); per-domain calibration (§4.6); external benchmark (§4.7); seeds and intervals (§4.1); adversarial, face-swap and fine-tune experiments (§4.10, §4.13); held-out faithfulness (§4.12); API, Docker, CI, licence, release (§5) |
| Final report | This document |

## 3. The system

**Pipeline.** Every clip is normalised identically (16 frames at 8 fps, centre crop, resize to 256, common JPEG) so frame
rate, resolution, aspect ratio and codec cannot be used as cues. Tools score the first window and, when the clip is long
enough, a second window at 2 s; scores are averaged in logit space.

**Tools.** `clip_univfd` (linear probe on frozen CLIP ViT-L/14), `synth_video` (LightGBM on embedding statistics),
`ml_univfd` and `ml_head` (intermediate-layer CLIP features), `temporal_head` (small transformer over frame embeddings),
`temporal` (optical-flow statistics) and `frequency` (spectral statistics). All return the common `ToolResult`.

**Fusion.** Logistic regression over tool logits, one model per subset of tools so that skipped tools are handled exactly,
fitted on out-of-fold scores where each group of generators is scored by tools that never saw it. The verdict is always this
output; no LLM can change it. An optional per-domain calibration replaces the 0.5 threshold with a split-conformal one fitted on
known-real clips of the deployment domain.

**Training data.** GenVideo training clips plus the modern generators of the training pool; ModelScope's training half; the
training halves of eight real sources (Pexels, Mixkit, DAVIS, SSv2, dashcam, HMDB51, Charades, EPIC-KITCHENS); one recompression /
resampling copy for half of the GenVideo training clips and a noise + H.264 copy for a further sixth. 20,961 clips in the manifest.

**Agent.** LangGraph state machine with three policies (run-all, scripted, local-LLM). Escalates when the probability is in
[0.25, 0.75] or the tools disagree; chooses actions from a fixed enum with JSON-schema-constrained decoding; falls back to the
scripted policy on invalid output; budget 12 calls and 180 s.

**Retrieval.** 28-chunk hand-written forensic knowledge base (BM25 by default; dense `bge-small` and hybrid available) and a case
memory built from training-split fakes only.

**Report.** A template fills the verdict and probability; Qwen3-4B writes claims; the guardrail removes claims with invalid
citations, numbers that do not match the evidence, universal quantifiers, qualifier mismatches, a value bound to the wrong tool
or frame, and categorical verdict wording.

**Models and hardware.** Qwen3-4B (agent and report) and Qwen2.5-VL-3B (VLM), 4-bit GGUF, on a 6 GB RTX 3060 laptop GPU, one
local model in VRAM at a time. Agent about 1.6 s per clip; report about 8 s.

## 4. Results

### 4.1 Leave-one-generator-out (the headline protocol)

Sixteen generators, each held out in turn; tools trained on the other fifteen; fusion calibrated on inner leave-generator-out
scores; scored against GenVideo test reals. Three seeds; per-generator 95 % intervals by bootstrap (`runs/logo_ci_final.json`).

| System | AUC | Fake recall | Real recall | Balanced acc | ECE |
|---|---|---|---|---|---|
| Best single tool, deployed (`ml_head`) | 0.979 | 91.5 % | 98.8 % | 95.2 % | 0.034 |
| **Fusion, deployed** | **0.996** | **94.6 %** | **98.5 %** | **96.5 % ± 0.1** | **0.037** |
| *Earlier models (15 generators, one seed):* | | | | | |
| Fusion, v1 (three new real sources) | 0.996 | 94.5 % | 98.5 % | 96.5 % | 0.038 |
| Fusion, augmentation-only (GenVideo reals) | 0.998 | 96.4 % | 98.1 % | 97.2 % | 0.025 |
| Fusion, first system | 0.996 | 95.1 % | 97.5 % | 96.3 % | 0.032 |

Fourteen of sixteen generators are at 96.9 to 99.3 %; cog 94.2 % (93.1–95.5). **Latte: 69.9 % (67.6–71.6)**. Averaged over the
48 folds, the false-positive rate on the eight new-source held-out halves is 7.4 % (Mixkit 25.3 %, Pexels 21.7 %, DAVIS 9.6 %,
the other five ≤ 2.8 %), and GenVidBench recall is 89.0–99.8 %.

### 4.2 Four generators held out together (3 seeds)

| System | AUC | Balanced acc | New-source FPR |
|---|---|---|---|
| **Fusion, deployed** | **0.981** | **86.4 ± 0.5 %** | **6.6 %** (8 sources) |
| Fusion, v1 | 0.983 | 88.2 ± 0.2 % | 8.3 % (3 sources) |
| Fusion, augmentation-only | 0.991 | 90.8 ± 0.1 % | 34.6 % (3 sources, none seen) |
| Fusion, first system | 0.986 | 89.0 ± 0.1 % | |
| Best single tool, deployed (`temporal_head`) | 0.910 | 85.4 % | |

Per generator, fake recall at 0.5 (3-seed mean, deployed): Veo 3 99.7 %, Wan 2 94.1 %, Sora 2 91.4 %, **Latte 41.3 %**; false
alarms on GenVideo test reals 1.0 %. Latte is 596 clips, 39 % of the held-out fakes, so it dominates the split. Each step that
broadened the real training data lowered the split (90.8 → 88.2 → 86.4 %) and lowered the false-positive rate on real video from
other sources far more (34.6 → 8.3 → 6.6 %).

### 4.3 Shortcut checks

| Baseline (same LOGO protocol, final data) | AUC | Balanced acc | New-source FPR |
|---|---|---|---|
| Raw container metadata only | **1.000** | 84.6 % | 0–0.6 % |
| Low-level appearance of normalised frames only | 0.769 | 69.3 % | 12–44 % |
| Fusion detector (deployed) | 0.996 | 96.5 % | 0–25 % |

Raw metadata separates real from fake perfectly, so the normalised protocol is mandatory, at training and at run time. Appearance
statistics still reach AUC 0.77, so part of the separability is style or content rather than generation artifacts. Audio is a
collection shortcut that flips: GenVideo reals all carry audio and GenVideo fakes none, but Sora 2, Veo 3 and Wan 2 fakes all
carry audio and the Pexels, HMDB51 and SSv2 reals none. Audio is therefore out of scope.

### 4.4 What was tried to improve the system

| Change | Outcome |
|---|---|
| Second backbone (DINOv2-B) | **Dropped.** Weaker across generators (AUC 0.92 vs 0.985), more false positives, no fusion gain |
| Second analysis window (2 s) | Kept; small: +0.2 point in the ablation |
| Third window (4 s) | **Not adopted.** AUC +0.004, no better balanced accuracy, false-positive rate or external recall |
| Intermediate-layer CLIP features | **Kept.** Fusion AUC 0.987 → 0.991 on the split; LOGO 96.6 → 97.3 % |
| Recompression augmentation | **Kept.** Heavy-compression fake recall 46–52 % → 72–80 % |
| Noise augmentation (blur kept unseen) | **Kept.** Noise recall 87.5 → 96–97 %; nothing else measurably changed |
| Eight real sources in training | **Kept.** New-source FPR 34.6 → 6.6 %; split 90.8 → 86.4 %, LOGO 97.2 → 96.5 % |
| ModelScope in training | **Kept.** Latte unchanged without it; new-source FPR 6.6 % with vs 8.4 % without |
| Fusion tools chosen by nested CV | **Not adopted.** 86.0 % vs 86.4 % (split), 96.5 % vs 96.5 % (LOGO) |
| Partial fine-tune of CLIP (last 4 blocks) | **Not adopted.** See §4.13 |

### 4.5 Real video from new sources

False-positive rate (%) on the held-out `test2` halves of eight non-GenVideo real sources. Row 1: deployed model, trained on all
eight training halves. Row 2: the rate on each source when that source alone was left out of training (leave-one-real-source-out).

| | Pexels | Mixkit | DAVIS | SSv2 | Dashcam | HMDB51 | Charades | EPIC | All 8 |
|---|---|---|---|---|---|---|---|---|---|
| Deployed (3 seeds) | 20.0 | 23.4 | 18.4 | 1.9 | 0.5 | 0.5 | 0.8 | 0.0 | 6.6 |
| Source never seen | 53.1 | 56.5 | 28.9 | 16.0 | 6.1 | 4.6 | 1.8 | 0.3 | |

Trained on GenVideo reals only, the detector called 95–99 % of Pexels stock footage fake. Diversity transfers partly: with seven
other sources in training, an unseen Pexels drops to 53 %, and five sources stay at ≤ 6 % even when unseen. Polished footage
(stock, curated scenes) stays hard, at 18–23 % even after training on half of it. Removing any one source moves the split by at
most ±1.6 points (86.1–88.0 %), so these gains are not bought with fake recall.

### 4.6 Per-domain calibration

The model that never saw a source plays the detector arriving in an unfamiliar domain; *k* known-real clips set a split-conformal
threshold (α = 0.05); 200 random draws per cell.

| Source (unseen) | FPR at 0.5 | FPR, k = 20 | Fake recall at 0.5 | Fake recall, k = 20 |
|---|---|---|---|---|
| Mixkit | 56.5 % | 4.4 % | 77.0 % | 22.5 % |
| Pexels | 53.1 % | 4.7 % | 76.8 % | 30.3 % |
| DAVIS | 28.9 % | 4.5 % | 75.7 % | 40.2 % |
| SSv2 | 16.0 % | 4.2 % | 75.5 % | 52.4 % |
| HMDB51 | 4.6 % | 4.9 % | 77.1 % | 70.3 % |
| EPIC | 0.3 % | 4.7 % | 73.7 % | 87.2 % |

The guarantee holds for every source (4.2–5.2 % mean; a single draw can reach 10–13 %). It is not free: where the domain looks
fake to the detector, recall collapses, because the detector cannot separate real from fake there. Calibration makes that visible
instead of hiding it in false alarms.

### 4.7 External generalisation (GenVidBench)

| GenVidBench subset | Clips | Deployed, split (3 seeds) | Deployed, LOGO mean | Trained without ModelScope |
|---|---|---|---|---|
| ModelScope (other half trained on) | 486 | 99.8 % | 99.8 % | 99.6 % (never seen) |
| Mora (not in training) | 500 | 98.4 % | 99.1 % | 99.0 % |
| Sora (2024 demos) | 51 | 90.2 % | 91.7 % | 88.2 % |
| Kling | 269 | 86.5 % | 89.0 % | 88.8 % |

All four transfer; Mora and ModelScope are caught even when no clip of them was seen. GenVidBench's real videos (49 GB and 80 GB
archives) were not downloaded, so false-positive rates on them are not measured.

### 4.8 Why Latte is missed

Latte clips are native 256×256 at 8 fps and pass through normalisation unscaled, unlike GenVideo reals. Swapping that history
between classes (150 clips per condition, deployed model): GenVideo reals re-encoded like Latte stay real (0.7 → 0.0 % flagged);
Sora 2 / Veo 3 / Wan 2 re-encoded like Latte stay fake (98.0 → 96.0 %); Latte upscaled to a real-like history is caught *less*
often (37.3 → 32.0 %). **The resampling-history hypothesis is rejected**: Latte is missed for what it shows. Real footage is different: re-encoding held-out Pexels clips like GenVideo
reals (640×360, CRF 28) doubles their false-positive rate (19.3 → 41.3 %), so encoding quality does shift the scores of real video.

### 4.9 Robustness (benign perturbations)

160 held-out fakes and 160 GenVideo test reals, 12 perturbations, same clips for every model (`runs/robustness4.json`).

| Perturbation | v1: AUC / fake recall / real recall | **Deployed** |
|---|---|---|
| clean | 0.988 / 89.4 / 98.1 | 0.989 / 84.4 / 98.1 |
| H.264 CRF 35 | 0.980 / 78.8 / 98.1 | 0.986 / 76.9 / 98.1 |
| double compression | 0.985 / 80.0 / 98.1 | 0.988 / 82.5 / 98.8 |
| Gaussian noise | 0.994 / 96.2 / 96.2 | 0.995 / 96.9 / 95.6 |
| blur (unseen) | 0.988 / 91.2 / 97.5 | 0.989 / 90.6 / 97.5 |
| VP9 / AV1 / HEVC (unseen) | 0.984–0.990 / 84–94 / 97.5–98.1 | 0.985–0.993 / 85–93 / 97.5–98.8 |
| colour / gamma (unseen) | 0.989 / 86.9 / 98.1 | 0.989 / 87.5 / 98.1 |
| **mean, all 12** | 88.1 / 97.7 | 87.5 / 97.9 |

AUC ≥ 0.985 under every perturbation. The models are within noise of each other (±5.5 points at n = 160); the deployed model's
lower clean recall is the Latte shortfall. Perturbed new-source reals were not tested.

### 4.10 Adversarial robustness (white-box PGD)

The attacker perturbs the 16 normalised frames within an L∞ ball (10 PGD steps through the four CLIP-based tools); 40 fakes are
pushed towards "real", 20 reals towards "fake". "Direct" feeds the attacked frames to the tools; "file" delivers them as H.264.

| ε (of 255) | Fakes flagged, direct / file | Reals flagged, direct / file |
|---|---|---|
| 0 | 92.5 % / 90.0 % | 0 % / 0 % |
| 2 | **0 %** / 57.5 % | **100 %** / 5 % |
| 4 | 0 % / 37.5 % | 100 % / 60 % |
| 8 | 0 % / 17.5 % | 100 % / 100 % |

**The detector is not adversarially robust.** An invisible perturbation flips every verdict on direct input; at 8/255 the attack
survives H.264 delivery for 83 % of fakes. The attack does not optimise through the codec, so the file column understates a
determined attacker.

**Randomised purification** (`--purify 4`: each window scored on 4 copies that are down-scaled and restored, JPEG-compressed at a
random quality and lightly noised) was then tested against the same attack and against an **adaptive** attack that optimises
through the defence (expectation over random purifications, straight-through JPEG gradient). 20 fakes, 10 reals, direct input:

| ε (of 255) | Fakes flagged: undefended / defended, naive / defended, adaptive | Reals flagged: undefended / naive / adaptive |
|---|---|---|
| 0 | 85 % / 65 % / 65 % | 0 % / 10 % / 10 % |
| 2 | 0 % / 55 % / 35 % | 100 % / 10 % / 20 % |
| 4 | 0 % / 55 % / **5 %** | 100 % / 10 % / **70 %** |
| 8 | 0 % / 35 % / **0 %** | 100 % / 30 % / **90 %** |

On 300 clean clips it costs 7 points of balanced accuracy (86.0 → 79.0 %; real false alarms 4.7 → 11.3 %), because purification is
itself a re-encoding. **It stops an attacker who ignores it, not one who adapts to it at 4/255 or more.** It is opt-in.

### 4.11 Ablations (full held-out split, 2,671 clips, deployed model)

| Configuration | AUC [95 % CI] | Balanced acc | Tool calls / clip |
|---|---|---|---|
| Best single tool (`synth_video`) | 0.967 [0.961, 0.973] | 81.4 % | 1.0 |
| Tools only, one window | 0.980 [0.976, 0.984] | 86.6 % | 7.0 |
| Tools only, two windows | 0.982 [0.978, 0.986] | 86.8 % | 9.3 |
| + case memory and retrieval | 0.982 [0.978, 0.986] | 86.7 % | 9.3 |
| Scripted agent | 0.979 [0.975, 0.983] | 86.5 % | 3.8 |

On a 200-clip subset the LLM agent, the scripted agent and run-all all reach 90.0 % balanced accuracy; the LLM agent uses 3.8 tool
calls at 1.59 s per clip against 3.7 calls at 0.02 s for the rules. **The LLM planner does not beat the scripted rules.**

### 4.12 Retrieval, VLM and reports (RQ3, RQ4)

- **Retrieval.** On the 24 authored queries every retriever saturates (recall@3 1.00). On the queries the agent actually issues for
  2,671 clips, precision@3 is 0.99 for BM25, 0.64 hybrid, 0.29 dense, so BM25 is the default. Retrieval changes no decision.
- **VLM.** Qwen2.5-VL-3B anomaly score on 30 clips: **AUC 0.14** (0.03–0.28), inverted. It reported anomalies on 15 of 15 real
  clips and 4 of 15 fakes. Replacing it with **Qwen3-VL-4B** gives AUC 0.44 (0.26–0.64, chance; 0.32 once repeated observations are
  counted once), and a direct "how likely is this AI-generated" prompt gives AUC 0.66 (0.46–0.82) while answering 0.85–0.95 for every
  clip. A larger VLM does not fix it. Evidence only, off by default, never fused.
- **Reports.** Three disjoint samples of 30 clips: 117, 111 and 119 claims written, 101, 91 and 97 kept. No claim was removed for
  a wrong citation, and two (third sample) for a number mismatch. Removals are universal quantifiers (13 / 11), wrong bindings (2 / 7), qualifiers (0 / 1) and verdict
  overreach (1 / 1). About 8 s per report.
- **Faithfulness, hand-labelled.** Every claim was labelled against its cited evidence (one annotator). On the development set
  (v1 reports, read while writing guardrail rules 5–6) the deployed guardrail keeps 0 of 96 unfaithful claims. **On held-out
  reports it keeps 6 of 91 (6.6 %, upper 95 % bound 13.8 %)**, against 11 of 99 (11.1 %) for the earlier rules; it removes 70 %
  of the unfaithful claims and 6 faithful ones. What slipped through bound the clip score to a frame, called 0.072 "moderate", or
  called a weak tool's score "strong evidence"; the rules were revised for these. **On a third sample, generated and labelled with
  the revised rules frozen, 3 of 97 kept claims are unfaithful (3.1 %, upper bound 8.8 %)**, and 81 % of unfaithful claims are
  removed. That sample exposed a tool-name bug in the binding rule (it read "temporal head" as the `temporal` tool) that removed 7
  faithful claims; with it fixed, 2 faithful claims are removed (in-sample). The guardrail checks patterns, not meaning.
- **Structured claims (default since 12 November).** Every failure above is the LLM *writing* a sentence. The LLM now only
  *selects* findings: a claim kind (`fusion`, `tool_score`, `listed_frames`, `tool_comparison`, `window_change`, `background`)
  and the evidence ids. Code renders each sentence from the cited values, and a selection that does not fit its kind is dropped.
  On a fourth held-out sample (30 fresh clips, seed 41, `runs/reports5/`): 115 selections, 23 dropped as malformed, **92 kept,
  0 unfaithful**, 5.8 s per report (was 9.3 s). The price is expressiveness: findings restate tool scores by design. The
  free-text mode (`claims="free"`) is what the numbers above measure.

### 4.13 Face swaps and fine-tuning

- **Face swaps (out of scope).** Five public pairs of a phone recording and the same recording with a generated face: originals
  0.18–0.51, swaps 0.07–0.95; one swap and one original flagged. The scores do not separate the conditions, as expected for a
  detector of *fully* generated video. A low probability says nothing about face manipulation.
- **Fine-tuning CLIP.** Training the last 4 of 24 blocks (2 epochs, the most a 6 GB GPU allows) raises the single CLIP model's AUC
  from 0.963 to 0.979 and lowers its stock-footage false alarms (Pexels 14.0 %, Mixkit 17.4 %), but its balanced accuracy (82.6 %)
  is no better than the frozen probe (83.9 %), below the fusion (86.8 % on the same seed), and its GenVidBench recall is lower
  (Kling 75.5 %, Sora 74.5 %). Not adopted.

### 4.14 Whole-video scan

The verdict uses the first two 2 s windows. `deepfake analyze --scan` also scores every 2 s window of the video and reports a
timeline. On 60 clips per group, held out from the deployed model:

| Group | First windows (verdict) | Any window ≥ 0.5 | Two consecutive windows ≥ 0.5 |
|---|---|---|---|
| Fakes (Sora 2, Veo 3, Wan 2) | 95.0 % | 96.7 % | 96.7 % |
| **6 s real, then 6 s fake** | 11.7 % | **96.7 %** | **96.7 %** |
| Real clips | 0 % | 8.3 % | 5.0 % |
| 6 s real, then 6 s of another real | 11.7 % | 23.3 % | 20.0 % |

The scan finds generated content that starts after the opening, usually at the exact window where it begins. More windows mean
more chances for a false alarm (real 0 → 5 %), and a cut between two real clips is flagged 20 % of the time, half of it from the
re-encoding of those clips rather than the cut. The report marks a result as *persistent* only when two consecutive windows are
flagged.

### 4.15 Production model and re-encoded real footage

Training on recompressed copies of real footage (`USE_AUG_REAL`) leaves the system split unchanged (AUC 0.980 vs 0.982,
new-source false positives 6.5 vs 6.6 %) and halves the effect of re-encoding held-out Pexels clips (flagged 28.7 % instead of
41.3 % when re-encoded like GenVideo; 19.3 % for both on the native files), but there it costs 9 points of recall on Latte, which
that model never saw. For the production model, trained on all 17 generators plus the fourth real batch, the comparison is:

| Production candidate | GenVideo test bal. acc | New-source false positives (Mixkit / Pexels) | Pexels: native → re-encoded | GenVidBench Kling / Mora / Sora |
|---|---|---|---|---|
| without re-encoded real copies | 99.1 % | 6.8 % (12.5 / 16.5 %) | 18.7 → 55.3 % | 87.7 / 98.6 / 90.2 % |
| **with them (shipped as `system2_full.joblib`)** | **99.3 %** | 7.0 % (13.3 / 15.5 %) | 16.7 → 34.0 % | 87.7 / 99.2 / 88.2 % |

More native stock footage made the model *more* sensitive to re-encoding; the re-encoded copies halve it at no measurable cost.
The production model cannot be evaluated on unseen generators (it has seen them all); `models/system2.joblib` remains the
evaluated v1.0 model behind every other number in this report.

### 4.16 Style, re-encoding and adversarial augmentation (stages 7–9)

Three augmentations were tested against false alarms on unseen real sources, sensitivity to re-encoding, and the white-box
attack. Each changes one thing against a **matched baseline**: the v1.0 recipe retrained on the current data, which includes
the fourth real batch (1,216 more Mixkit and 143 more Pexels clips, half trained on). Every run is one seed (seed 0) of the
four-generator split.

- **Style:** colour grading, sharpening, vignette and H.264 at CRF 18–45 on a further sixth of the training rows (`USE_AUG_STYLE`).
- **Style + re-encoded real:** the style copies plus the recompressed real-footage copies of §4.15 (`USE_AUG_REAL`).
- **Adversarial:** PGD copies of 200 fake and 200 real training clips, at ε of 2, 4 or 8/255, made with the attack of §4.10
  against v1.0 (`USE_AUG_ADV`).

The fourth batch also enlarged the Mixkit and Pexels `test2` halves, so the v1.0 row below uses a smaller real test set. Compare
the augmentations with the matched baseline only.

| Model (four generators held out, seed 0) | AUC | Balanced acc | Latte recall | New-source FPR: all / Pexels / Mixkit / DAVIS | GenVidBench Kling / Sora |
|---|---|---|---|---|---|
| v1.0 (earlier test set) | 0.982 | 86.8 % | 42.8 % | 6.6 / 20.5 / 23.9 / 15.8 % | 86.2 / 90.2 % |
| **Matched baseline** | **0.983** | **86.9 %** | **44.1 %** | **5.9 / 13.4 / 11.8 / 7.9 %** | 84.4 / 84.3 % |
| + style | 0.978 | 85.6 % | 36.9 % | 6.0 / 13.7 / 11.3 / 10.5 % | 85.1 / 80.4 % |
| + style + re-encoded real | 0.977 | 85.1 % | 34.9 % | 6.7 / 15.5 / 13.3 / 7.9 % | 83.3 / 84.3 % |
| + adversarial | 0.979 | 86.2 % | 41.6 % | 7.4 / 18.0 / 14.3 / 15.8 % | 87.0 / 90.2 % |

GenVidBench Sora is 51 clips, so one clip is 2 points.

False-positive rate (%) on a real source left out of training (leave-one-real-source-out):

| Model | Pexels | Mixkit | DAVIS | SSv2 |
|---|---|---|---|---|
| v1.0 (before the fourth batch) | 53.1 | 56.5 | 28.9 | 16.0 |
| **Matched baseline** | **32.6** | **51.1** | **18.4** | **16.0** |
| + style | 26.8 | 45.6 | 26.3 | 14.8 |
| + style + re-encoded real | 36.9 | 51.6 | 21.1 | 15.6 |

Re-encoding probe of §4.8 (150 clips per condition). No probe was run on the matched baseline, so this compares with v1.0:

| Model | Held-out Pexels flagged: native → re-encoded like GenVideo | Latte flagged |
|---|---|---|
| v1.0 | 19.3 → 41.3 % (+22) | 37.3 % |
| + style | 16.0 → 44.7 % (+29) | 32.7 % |
| + style + re-encoded real | 16.7 → 32.7 % (+16) | 26.7 % |

White-box PGD of §4.10 (same 40 fakes and 20 reals; the attack is recomputed against each model):

| ε (of 255) | Fakes flagged, direct: v1.0 / adversarial | Fakes flagged, file: v1.0 / adversarial | Reals flagged, direct | Reals flagged, file: v1.0 / adversarial |
|---|---|---|---|---|
| 0 | 92.5 / 85.0 % | 90.0 / 85.0 % | 0 / 0 % | 0 / 0 % |
| 2 | 0 / 0 % | 57.5 / 85.0 % | 100 / 100 % | 5 / 0 % |
| 4 | 0 / 0 % | 37.5 / **97.5 %** | 100 / 100 % | 60 / **0 %** |
| 8 | 0 / 0 % | 17.5 / **97.5 %** | 100 / 100 % | 100 / **0 %** |

What this shows:
- **More real data did more than any augmentation.** The fourth batch, mostly Mixkit stock footage, cut an unseen Pexels from
  53.1 to 32.6 % and an unseen DAVIS from 28.9 to 18.4 %. An unseen Mixkit stays at about 50 % under every recipe.
- **Style augmentation** moved unseen-source false alarms both ways: Pexels −5.8, Mixkit −5.5, SSv2 −1.2 and DAVIS +7.9 points.
  It cost 1.3 points of balanced accuracy and 7.2 points of Latte recall. It was not more robust to the 12 benign perturbations
  of §4.9 either (same 320 clips; mean fake recall 86.5 against 87.5 % for v1.0, real recall 96.8 against 97.9 %). With 20
  known-real clips for calibration (§4.6), it keeps more recall on an unseen Pexels and Mixkit (40.2 and 29.2 % against 30.3 and
  22.5 % for v1.0), but no matched baseline was calibrated, so the gain cannot be separated from the extra data. **Not adopted.**
- **Style + re-encoded real** is the least sensitive to re-encoding (+16 points), but its unseen-source false alarms are back at
  or above the baseline and it catches the fewest Latte clips (34.9 %). **Not adopted.**
- **Adversarial training** cost 0.7 points of balanced accuracy and raised new-source false alarms (7.4 against 5.9 %; DAVIS 15.8
  against 7.9 %). Under attack, the linear CLIP probe became robust (78 % of attacked fakes still flagged at 2/255, against 10 %),
  but the intermediate-layer tools and the temporal head did not (0 %), so the fused verdict still flips on every clip given
  direct input. Attacked frames now lose their effect after H.264 delivery, but this attack does not optimise through the codec,
  and no adaptive attack was run against this model. **Not adopted.**

None of the three changes the production model or v1.0. All results are one seed; differences of a few points are within noise.

### 4.17 Framing and very low resolution

The same clips, re-framed with ffmpeg and scored by v1.0 (`runs/framing_probe.json`): 120 held-out fakes (Sora 2, Veo 3, Wan 2,
Latte), 60 GenVideo test reals and 60 new-source reals.

| Framing | Fakes flagged | GenVideo reals flagged | New-source reals flagged |
|---|---|---|---|
| Native | 85.8 % | 0 % | 8.3 % |
| Vertical 9:16 crop | 86.7 % | 1.7 % | 8.3 % |
| Vertical, blurred background (social media) | 85.8 % | 1.7 % | **23.3 %** |
| Letterbox 2.39:1 | **73.3 %** | 1.7 % | 15.0 % |
| Pillarbox 4:3 | 86.7 % | 0 % | 8.3 % |
| 144p | 75.0 % | 0 % | **31.7 %** |
| 96p | 82.5 % | 8.3 % | **46.7 %** |

Cropping to portrait and pillarboxing change nothing. Letterbox bars cost 12 points of fake recall. Real footage from new
sources looks fake when it is very small or framed over a blurred copy of itself: 96p real clips are flagged 47 % of the time.
With 60 reals per group, one clip is 1.7 points. Low-resolution and re-framed real video should be calibrated (§4.6) or treated
as out of scope.

## 5. Engineering notes

- **GPU.** No root and no CUDA compiler were available. A user-space CUDA 13.4 toolkit and gcc 14 were installed with micromamba
  and llama.cpp was rebuilt against them. The LLM agent went from 7.8 s to 1.6 s per clip.
- **VLM memory.** The image encoder's default warm-up reserves ~4.9 GB for a 1288×1288 dummy image, which does not fit next to
  the language model; the failed reservation then crashed (segfault) on the first real image. The warm-up is now skipped and the
  image size capped; the 256×256 keyframes are encoded exactly as before.
- **Memory.** 15 GB of RAM; heavy jobs run one at a time. Feature banks are built once as memory-mapped fp16 caches keyed by
  the source files (bit-identical to the in-memory version; peak 3.2 GB to build), so the eight-source data fits.
- **Long jobs.** Evaluations ran as detached stage scripts (`scripts/run_stage{1..9}.sh`) that log each step's exit code;
  jobs started without `setsid` were killed when the session ended. A bug that logged every step's exit code as 0 was fixed.
  Stage 7 stopped when the laptop shut down from overheating; the robustness script resumes and skips saved perturbations
  (`RESUME=1`).
- **GPU sharing.** Stage 9 twice ran out of GPU memory because other programs held about 2.7 GB of the 6 GB. The temporal head
  now keeps its training rows in pinned system memory and copies each batch of 128 to the GPU. The batch order still comes from
  the GPU's random generator, so the trained model is unchanged (a unit test checks this).
- **Network.** About 0.2 to 1 MB/s throughout; this, not compute, dominated the schedule.
- **Credentials.** A Hugging Face token pasted in chat was used only as an environment variable and never written to a file;
  it should be revoked.
- **Bugs found and fixed during evaluation.** A knowledge-base parser that loaded one chunk of 25; a resolution / frame-rate
  shortcut in the first model, removed by normalisation; an agent crash (TypeError) on undecodable files, now a clear error;
  a face-swap sample listed as `5.mov` but stored as `5.MOV`; a Latte probe that included Pexels clips the model had trained on.
- **Packaging.** `pip install .[rag,api]` verified in a clean Python 3.12 environment; `deepfake` CLI; FastAPI job API
  (`POST /v1/jobs`, `GET /v1/jobs/{id}`, `GET /v1/health`); CPU Docker image built and smoke-tested in CI (the local machine has no root
  for Docker); exact versions in `requirements-lock.txt`.
- **Tests.** 86 unit tests pass (metrics, normalisation, knowledge-base parsing, guardrail rules, templated verdict, agent control
  flow and error handling, generator-disjoint splits, calibration, fusion selection, API, retrieval relevance rule, annotation
  coverage, whole-video scan summary, structured claims, temporal-head training from host memory). The trained models and the LLM prompts are not unit tested.

## 6. Not implemented or not completed

Face, audio, AV-sync and provenance tools (out of scope; audio is a collection shortcut); Grad-CAM (replaced by a per-frame
timeline); cross-encoder reranker (BM25 suffices on the agent's queries); VLM features in fusion (VLM failed validation);
DeeperForensics-1.0, FaceForensics++ and DeepSpeak (access requests pending), hence no face-swap measurement beyond five pairs;
GenVidBench's real videos; full fine-tuning of the backbone; certified defences, and adversarial training at scale (input
purification and adversarial training on 400 clips were tried, §4.10 and §4.16).

## 7. Limitations that bound every claim

1. **Unseen real sources.** A source never seen in training is flagged at up to 57 %; polished footage stays at 18–23 % even when
   trained on (13–16 % for the production model). Eight sources are not coverage. Re-encoding real footage still raises its false
   alarms by ~17 points with the production model. Style and re-encoding augmentation do not fix this (§4.16), and very low
   resolution or social-media framing raises false alarms on real footage to 23–47 % (§4.17).
2. **Shortcuts reduced, not removed** (appearance-only AUC 0.77; metadata 1.00; audio identifies the collection).
3. **Protocol dependence:** 96.5 % (LOGO) vs 86.4 % (four held out). Latte is the consistent failure.
4. **Reused test sets:** 1,159 GenVideo test reals and 2,196 new-source clips are scored in every fold.
5. **Not adversarially robust;** purification stops only a non-adaptive attacker and costs 7 points, and adversarial training
   on 400 clips leaves the direct white-box attack fully effective; benign perturbations are handled (AUC ≥ 0.985).
6. **Agent and retrieval contributions are small or null;** the VLM failed with two models. With free-text claims, about 1 in 30
   kept claims is unfaithful (upper bound 8.8 %); with structured claims (the default), 0 of 92, but they only restate scores.
7. **Single runs and small samples** outside LOGO and the split (adversarial 60 + 30 clips, VLM 30, reports 3 × 30, face swaps 5,
   scan 4 × 60, framing 120 + 120). Every stage 7–9 comparison is one seed.
8. **Authored knowledge base and queries;** optimistic retrieval numbers.

The full list is in README §8.

## 8. Recommended next steps (in order of value)

1. **More real-video diversity**, chosen to be unlike the current eight (broadcast, drone, screen recordings, smartphone HDR, film,
   animation), with leave-one-source-out as the standard metric. This is the binding constraint: the fourth real batch moved
   unseen-source false alarms more than any augmentation did (§4.16).
2. **Ship calibration with deployments:** a small labelled sample of the target footage to set the threshold, and report recall at
   that threshold so users see when the detector cannot separate the domain.
3. **Latte-like generators:** more short, low-resolution, low-motion fakes so the detector does not learn "small and static means real".
   Every augmentation tried lowered Latte recall (§4.16).
4. **Adversarial hardening** if the system faces adaptive attackers: input purification is not enough (§4.10), and 400
   adversarial copies made only the linear CLIP probe robust (§4.16). Next would be many more copies, regenerated against the
   model being trained, measured with an attack that optimises through the codec.
5. **Framing:** calibrate on, or refuse, very low-resolution and re-framed footage (§4.17).
6. **Face-swap control** on FaceForensics++ / DeeperForensics / DeepSpeak once access is granted, to document the scope boundary.
7. Replace the LLM planner with the scripted policy, or give it a decision it can influence (for example, flagging
   out-of-distribution footage before calibration).
8. A semantic check for reports (a second model, or entailment against the evidence), and a second annotator.

## 9. Deliverables

| Item | Location |
|---|---|
| Code | `deepfake/`, `scripts/` (git repository, MIT licence) |
| Trained system | `models/system2.joblib` (evaluated v1.0; GitHub release v1.0.0, `deepfake fetch-model`); `models/system2_full.joblib` (production, all generators; not yet released); earlier models for comparison |
| Local LLMs | `models/llm/` (not committed; download instructions in the README) |
| Results | `runs/*.json`, logs in `runs/logs/`, sample reports in `runs/reports2/` to `runs/reports5/`, earlier results in `runs/archive_v1/` |
| Stage 7–9 models | `runs/stage7_models/` (style, re-encoded, adversarial, baseline and leave-one-source-out models; not committed) |
| Faithfulness labels | `runs/report_faithfulness_annotations.csv` (development), `..._reports3.csv` (held-out for rules 1–6), `..._reports4.csv` (held-out for the revised rules) |
| Figures | `docs/figures/` |
| Knowledge base | `docs/kb/chunks.md` |
| Paper draft | `docs/paper.md`, `docs/references.bib` (author names TBD) |
| PDFs | `docs/Final_Report.pdf`, `Research_Paper_Draft.pdf`, `Presentation_Report.pdf`, `Graphs.pdf`, `Limitations.pdf`, `References_and_Data.pdf`, `Architecture_Explained.pdf` |
| Packaging | `pyproject.toml`, `requirements-lock.txt`, `Dockerfile`, `.github/workflows/tests.yml` |
| README | `README.md` |
