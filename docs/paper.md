# Fusing Frozen-Backbone Forensic Tools, Retrieval and a Local-LLM Agent to Detect Fully AI-Generated Video: An Evaluation Under Generator and Real-Source Shift

*Draft for submission. Authors: TBD. Code (MIT), configs, split files and the deployed model: this repository. Dataset videos are not redistributed.*

## Abstract

We build and evaluate an agentic detector for fully AI-generated video that runs entirely on local models and a 6 GB GPU.
Forensic tools score a clip; a calibrated fusion classifier, never an LLM, produces the verdict; a local LLM agent chooses which
evidence to gather; retrieval supplies forensic context; and a local LLM writes a report whose claims must cite tool outputs.
Under leave-one-generator-out evaluation over 16 generators (three seeds), fusion reaches 0.996 AUC and 96.5 ± 0.1 % balanced
accuracy at a fixed 0.5 threshold, and fakes from an independent benchmark (GenVidBench) are caught at 86.5–99.8 %. With four
generators held out together, balanced accuracy is 86.4 ± 0.5 % (AUC 0.981), because one generator (Latte) is caught only 41 % of
the time. The most consequential findings concern the *real* class. Trained on the real clips of one collection, the detector
called 95–99 % of Pexels stock footage fake. With half of each of eight diverse real sources in training, the false-positive rate on
their held-out halves is 6.6 %, and leave-one-real-source-out training shows that diversity transfers in part: an unseen Pexels
drops from 96 % to 53 %, and five of eight sources stay at or below 6 % when unseen. Polished footage (stock, curated scenes) remains
hard. Split-conformal calibration with 20 known-real clips brings any unseen domain to about 5 % false positives, at a recall cost
that is large exactly where the domain looks synthetic. Augmentation keeps AUC at or above 0.985 under twelve benign
perturbations, but a white-box PGD attack of 2/255 flips every verdict, and randomised input purification stops only an
attacker who ignores it. In ablations, fusion beats the best single tool, the
LLM planner matches a hand-written rule policy at about 100 times the cost, and retrieval changes no decision. A VLM inspector
failed validation (AUC 0.14 inverted; 0.44 with a larger model). On held-out, hand-labelled reports, a six-rule guardrail lets
6.6 % unfaithful claims through (11.1 % with the first four rules), and 3.1 % after a revision tested on a third sample. Training on
re-encoded copies of real footage halves the detector's sensitivity to how real footage was encoded. Against a matched baseline,
style augmentation, style plus re-encoded real footage, and adversarial training each failed to lower false alarms on every unseen
real source and each lowered Latte recall, while more real training data did lower them. Adversarial training on 400 clips leaves
the white-box attack fully effective on direct input. When the LLM only selects findings and code renders the sentences, 0 of 92
kept claims are unfaithful. We report these as findings, not as confirmation of the architecture.

## 1. Introduction

Text-to-video models now produce clips that are hard to tell from camera footage. Detectors trained on one set of generators often
fail on new ones, so generalisation across generators is the usual focus. We argue that generalisation across *real* sources matters
at least as much: a detector deployed on ordinary footage meets many more real clips than fake ones, so its false-positive rate on
unfamiliar real video decides whether it is usable. LLM-based systems are tempting for explanation, but language models are poor at
judging pixels. We therefore keep the detection signal in forensic models, and give the LLM, retrieval and agent layers narrower
jobs: choosing evidence, supplying context and explaining a verdict they cannot change.

**Research questions.** RQ1: does fusing complementary tools generalise to unseen generators better than the best single tool?
RQ2: does an LLM agent that chooses what to run beat a run-all pipeline and a rule policy? RQ3: does retrieval help? RQ4: can a small
local LLM write reports whose claims are traceable to, and faithful to, the evidence? RQ5: how robust is the system to benign
perturbations and to a white-box attacker? RQ6: does the detector generalise to real footage from sources it was not trained on,
and can a few known-real clips from a new domain correct it?

**Contributions.** (i) A complete local pipeline with a shared tool interface, calibrated fusion that handles missing tools, an agent
with three policies, and a guardrailed report generator, released with its model. (ii) An evaluation under generator shift with
seed repeats, per-generator intervals, shortcut baselines and an external benchmark. (iii) A real-source evaluation over eight
sources with leave-one-real-source-out training, per-domain conformal calibration, and a re-encoding swap experiment that separates
encoding history from content. (iv) Negative and null results for the agent, retrieval, VLM and report layers, including a held-out,
hand-labelled measurement of report faithfulness, and a white-box attack.

## 2. Related work

**AI-generated video detection.** Benchmarks have grown from a few generators to millions of clips: GenVideo [@chen2024demamba]
pairs many generators with real clips from existing video datasets and proposes DeMamba, a spatio-temporal Mamba module on top of
an image backbone;
GenVidBench [@ni2026genvidbench] builds cross-source and cross-generator pairs specifically so that train and test fakes share
neither generator nor prompt source. AIGVDet [@bai2024aigvdet] fuses a spatial RGB stream with an optical-flow stream; DIVID
[@liu2024divid] adds diffusion reconstruction error to CLIP features. Corvi et al. [@corvi2025seeing] argue that detectors should
be trained on a single generator with forensic-oriented, wavelet-domain augmentation so that they learn low-level traces
rather than semantics. We differ in two ways: our detectors are frozen-backbone tools combined by calibrated fusion, and we evaluate
shift in the *real* class (leave-one-real-source-out) as well as in the fake class.

**Frozen foundation features for synthetic media.** UnivFD [@ojha2023univfd] showed that a linear probe on frozen CLIP
[@radford2021clip] features generalises across image generators far better than detectors trained end-to-end; Cozzolino et al.
[@cozzolino2024raising] reached similar conclusions with few-shot CLIP probes. Our `clip_univfd` tool is this baseline applied per
frame; the multi-layer tools extend it to intermediate CLIP blocks. DINOv2 [@oquab2024dinov2] was evaluated as a second backbone
and dropped.

**Dataset bias and shortcuts.** Grommelt et al. [@grommelt2024fakejpeg] showed that JPEG compression and image size alone separate
real from fake in popular image benchmarks, so detectors can learn the format rather than the generator. Sundara Rajan et al.
[@rajan2025aligned] align real and fake images through the same autoencoder to remove such cues, and Stay-Positive
[@rajan2025staypositive] argues that detectors should ignore features of the real class, since spurious real-class features are what
fail on new real data. Our normalised ingestion and shortcut baselines follow the first line of work; our real-source results are
direct evidence for the second.

**Agents, retrieval and explanation.** Tool-using LLM agents interleave reasoning and actions [@yao2023react]; retrieval
augmentation conditions generation on retrieved text [@lewis2020rag]. We use both but restrict them: the agent chooses which
forensic tools to run, retrieval (BM25 [@robertson2009bm25] and dense `bge-small` embeddings [@xiao2024cpack]) supplies context
for the report, and neither can change the fused probability. The local models are Qwen3-4B [@qwen3] and Qwen2.5-VL-3B
[@qwen25vl].

**Calibration and attacks.** Fusion outputs are Platt-style logistic probabilities [@platt1999]. Per-domain thresholds use split
conformal prediction [@vovk2005alrw; @angelopoulos2023gentle], which bounds the false-positive rate on exchangeable real clips of a
domain. White-box robustness is tested with projected gradient descent [@madry2018pgd], which is known to defeat image deepfake
detectors [@carlini2020evading].

**Face manipulation.** Face-swap and reenactment detection (FaceForensics++ [@rossler2019ffpp], DeeperForensics-1.0
[@jiang2020deeperforensics]) is a different task from detecting fully synthetic video; we test it only as an out-of-scope check.

## 3. Method

**Normalised ingestion.** Every clip goes through the same pipeline: 16 frames at a fixed 8 fps, centre square crop, area resize to
256 px, and a common JPEG round trip. This removes frame rate, resolution, aspect ratio and codec as cues. A clip is scored on its
first 2 s window and, if long enough, a second window at 2 s; window scores are averaged in logit space.

**Tools.** Seven tools return a common result (id, score, confidence, evidence). Five read frozen CLIP ViT-L/14 features: a linear
probe on the final embedding (`clip_univfd`), a gradient-boosted model over embedding statistics (`synth_video`), a small
transformer over the frame sequence (`temporal_head`), and a linear probe and a transformer over CLS tokens from intermediate blocks
8, 12, 16, 20 and 24 (`ml_univfd`, `ml_head`). Two hand-crafted tools use optical-flow statistics and frequency spectra.

**Training data and augmentation.** Fakes from the training generators; reals from GenVideo and the training halves of eight other
real sources (§4). One degraded copy for half of the GenVideo training clips (H.264 at two strengths, 0.5× downscale, crop, double
compression, low-resolution resample) and a Gaussian-noise + H.264 copy for a further sixth. Blur is deliberately excluded so that
it can serve as an unseen control. Copies and strengths are chosen deterministically from the clip id.

**Fusion.** Logistic regression over tool logits, one model per tool subset so skipped tools are handled exactly, fitted on
out-of-fold scores in which each group of generators is scored by tools that never saw it. The threshold is 0.5. We also tested
choosing the tool subset by nested cross-validation on the training out-of-fold scores (§5.9).

**Per-domain calibration.** Given *k* known-real clips from a deployment domain, the threshold is set to the ⌈(k+1)(1−α)⌉-th
smallest of their fused probabilities (split conformal, α = 0.05), which bounds the expected false-positive rate on further
exchangeable real clips of that domain by α; k ≥ 19 is required. The report shows the domain-adjusted probability next to the raw one.

**Agent.** A LangGraph state machine. The agent escalates when the provisional probability is in [0.25, 0.75] or tools disagree by
more than 0.5. Actions are a fixed enum chosen by Qwen3-4B with schema-constrained decoding, falling back to a scripted policy on
invalid output. Baselines: run-all and the scripted policy.

**Retrieval.** 28 hand-written forensic chunks, retrieved with BM25 by default; dense (`bge-small-en-v1.5` in embedded Qdrant) and
hybrid (reciprocal-rank fusion) modes are available. A case memory stores training-split embeddings of known fakes.

**Report and guardrail.** The verdict is filled by a template from the fusion output. Qwen3-4B writes claims, and six rules remove a
claim that (1) cites a non-existent evidence id, (2) contains a number not in the cited evidence, (3) uses a universal quantifier,
(4) mismatches a qualifier, (5) binds a value to a tool or frame it does not belong to, or (6) uses categorical verdict wording
("confirms", "proves"). Rules 5 and 6 were added after reading a development set of reports (§5.8).

## 4. Experimental setup

**Data.** 20,961 clips. GenVideo (ten shards of the public mirror): 12,015 clips, 6,053 real, ten generators. Five modern generators
(Sora 2, Veo 3, Kling, Wan 2, HunyuanVideo): 2,733 fakes. GenVidBench [@ni2026genvidbench]: 1,000 ModelScope fakes (half for training,
half external) and 820 external fakes from Sora (2024), Kling and Mora that are never trained on. Eight real sources disjoint from
GenVideo's: Pexels and Mixkit stock footage (575, 600), HMDB51 film and web clips (1,000), Something-Something v2 phone clips (1,000),
EPIC-KITCHENS head-mounted video (600), Charades home video (400), dashcam driving (128) and DAVIS curated scenes (90). Each
new-source clip is assigned by hash to a training half or a held-out half (`test2`, 2,196 clips) that is never trained on.

**Protocols.** *Leave-one-generator-out (LOGO):* each of 16 generators is held out in turn; fusion is calibrated on inner
leave-generator-out scores; three seeds, per-generator bootstrap intervals. *System split:* Sora 2, Veo 3, Latte and Wan 2 are held
out together, three seeds; all later experiments use this split and its exported model. Held-out fakes are scored against held-out
GenVideo test reals; new-source false-positive rates are reported separately on `test2`. *Leave-one-real-source-out (LSOO):* one
real source is removed from training entirely, for each of the eight. *External:* GenVidBench fakes never trained on.
**Metrics:** AUC, balanced accuracy at 0.5 (mean of fake and real recall, since held-out sets are not balanced), false-positive
rate on real clips, ECE and 95 % bootstrap CIs. Nothing is tuned on held-out data.

## 5. Results

### 5.1 Detection under generator shift (RQ1)

**Table 1. LOGO, macro average over 16 generators, three seeds (deployed recipe).**

| Tool | AUC | Balanced acc | ECE |
|---|---|---|---|
| clip_univfd | 0.987 | 93.2 % | 0.041 |
| synth_video | 0.990 | 93.6 % | 0.057 |
| temporal_head | 0.973 | 94.2 % | 0.044 |
| ml_univfd | 0.979 | 94.0 % | 0.042 |
| ml_head | 0.979 | 95.2 % | 0.034 |
| temporal | 0.743 | 68.0 % | 0.153 |
| frequency | 0.651 | 61.0 % | 0.154 |
| **Fusion** | **0.996** | **96.5 ± 0.1 %** | **0.037** |
| Fusion, GenVideo reals only (augmented; 15 generators, one seed) | 0.998 | 97.2 % | 0.025 |
| Fusion, first system (CLIP final layer only; 15 generators, one seed) | 0.996 | 96.3 % | 0.032 |

Fourteen of 16 generators reach 96.9 to 99.3 %; cog reaches 94.2 % (95 % CI 93.1–95.5) and Latte 69.9 % (67.6–71.6). Fusion
improves on the best single tool by 1.3 points.

**Table 2. System split (Sora 2, Veo 3, Latte, Wan 2 held out together; 3 seeds).**

| | AUC | Balanced acc | FPR, new real sources |
|---|---|---|---|
| synth_video | 0.970 | 82.0 % | |
| temporal_head | 0.910 | 85.4 % | |
| Fusion, first system | 0.986 | 89.0 ± 0.1 % | |
| Fusion, GenVideo reals only (augmented) | 0.991 | 90.8 ± 0.1 % | 34.6 % (3 sources) |
| Fusion, three new real sources | 0.983 | 88.2 ± 0.2 % | 8.3 % (3 sources) |
| **Fusion, eight new real sources (deployed)** | **0.981** | **86.4 ± 0.5 %** | **6.6 %** (8 sources) |

Per generator, fake recall is 99.7 % (Veo 3), 94.1 % (Wan 2), 91.4 % (Sora 2) and 41.3 % (Latte), with 1.0 % false alarms on
GenVideo reals. Latte makes up 39 % of the held-out fakes. RQ1 is supported: fusion beats every single tool in AUC and balanced
accuracy. Each broadening of the real training data lowered the split, almost entirely through Latte, and lowered false alarms on
other real sources far more.

**External fakes.** GenVidBench fakes never trained on are caught at 99.8 % (ModelScope's held-out half), 98.4 % (Mora, a
generator absent from training), 90.2 % (Sora, 2024) and 86.5 % (Kling) on the split (3-seed means); a model trained without any
ModelScope clip still catches 99.6 % of them.

*Figure 1: `docs/figures/logo_per_generator.png`. Balanced accuracy on each held-out generator (LOGO): first system, augmentation-only model, and the deployed model with 95 % bootstrap intervals over three seeds; the dashed line marks the 92 % target.*

### 5.2 Shortcut controls

| Baseline (LOGO, final data) | AUC | Balanced acc | FPR, new real sources |
|---|---|---|---|
| Raw container metadata | 1.000 | 84.6 % | 0–0.6 % |
| Low-level appearance of normalised frames | 0.769 | 69.3 % | 12–44 % |
| Fusion (deployed) | 0.996 | 96.5 % | 0–25 % |

Evaluation on native files would reward the container rather than detection. Normalisation does not remove all non-artifact signal:
appearance statistics alone reach AUC 0.77 and call 12–44 % of new-source reals fake. Audio presence is a collection shortcut that
flips sign between datasets (GenVideo reals carry audio and its fakes do not; Sora 2, Veo 3 and Wan 2 fakes carry audio and three of
the new real sources do not), so audio is excluded.

### 5.3 Real footage from new sources (RQ6)

**Table 3. False-positive rate (%) on held-out real clips (`test2`).** Row 1: trained on all eight sources' training halves. Row 2:
the rate on each source when that source alone was removed from training (LSOO, one seed each).

| | Pexels | Mixkit | DAVIS | SSv2 | Dashcam | HMDB51 | Charades | EPIC | All |
|---|---|---|---|---|---|---|---|---|---|
| All eight seen (3 seeds) | 20.0 | 23.4 | 18.4 | 1.9 | 0.5 | 0.5 | 0.8 | 0.0 | 6.6 |
| This source unseen | 53.1 | 56.5 | 28.9 | 16.0 | 6.1 | 4.6 | 1.8 | 0.3 | |

A detector trained on one collection's reals learns that collection's look as "real": with GenVideo reals only, 95–99 % of Pexels
stock footage receives a probability above 0.99. With two other new sources in training, an unseen Pexels was still flagged at
95.7 %; with seven, at 53.1 %, and five of the eight sources stay at or below 6 % when unseen. **RQ6 is answered partly
positively:** real-source diversity transfers, but not completely, and the sources that stay hard are polished ones (stock footage
and curated scenes, 29–57 % unseen, 18–23 % seen), which is the look modern generators aim for. Removing any one source changes the
split by at most ±1.6 points (86.1–88.0 %).

**Is it encoding history?** Latte clips are native 256 px at 8 fps, while GenVideo reals are downscaled from 640×360. We swapped
encoding histories across classes (150 clips per condition, deployed model): re-encoding GenVideo reals like Latte left their
false-positive rate at 0.0–0.7 %; re-encoding Sora 2 / Veo 3 / Wan 2 like Latte left recall at 96–98 %; and upscaling Latte to a
real-like history lowered its recall from 37 % to 32 %. The Latte failure follows content, not encoding. Real footage behaves differently:
re-encoding held-out Pexels clips exactly like GenVideo reals (640×360, 24 fps, CRF 28) doubles their false-positive rate (19.3 % to
41.3 %), whereas the earlier GenVideo-only model moved the other way (98.7 % to 81.3 %). Encoding quality shifts real-footage scores
by about 20 points, so a false-positive rate measured on one encoding of a source does not transfer to another.

### 5.4 Per-domain calibration (RQ6)

The LSOO model plays a detector arriving in a domain it never saw; *k* known-real clips set the conformal threshold, and the rest of
that source and the held-out fakes measure the result (200 random draws).

| Source (unseen) | FPR at 0.5 | FPR, k = 20 | Fake recall at 0.5 | Fake recall, k = 20 |
|---|---|---|---|---|
| Mixkit | 56.5 % | 4.4 % | 77.0 % | 22.5 % |
| Pexels | 53.1 % | 4.7 % | 76.8 % | 30.3 % |
| DAVIS | 28.9 % | 4.5 % | 75.7 % | 40.2 % |
| SSv2 | 16.0 % | 4.2 % | 75.5 % | 52.4 % |
| Dashcam | 6.1 % | 5.2 % | 73.3 % | 70.6 % |
| HMDB51 | 4.6 % | 4.9 % | 77.1 % | 70.3 % |
| Charades | 1.8 % | 4.6 % | 73.8 % | 78.0 % |
| EPIC | 0.3 % | 4.7 % | 73.7 % | 87.2 % |

The false-positive guarantee holds in every domain (4.2–5.2 %; the 90th percentile of a single draw is 10–13 %). Where the domain
looks synthetic to the detector, recall collapses: calibration cannot create separability, but it exposes its absence instead of
hiding it in false alarms. Where the domain looks clearly real, the threshold falls and recall rises.

### 5.5 Robustness (RQ5)

**Benign perturbations.** On 160 held-out fakes and 160 reals, AUC stays between 0.985 and 0.995 under H.264 (CRF 28, 35), 0.5×
resize, 80 % crop, noise, double compression and five perturbations never seen in augmentation (blur, VP9, AV1, HEVC,
colour/gamma). Fake recall at 0.5 is lowest under CRF 35 (76.9 %), against 46–52 % for the same features without augmentation;
mean fake / real recall over all twelve is 87.5 / 97.9 %.

*Figure 2: `docs/figures/robustness.png`. AUC and fake recall after each perturbation for the first system (100 clips), v1 and the deployed model (320 clips); shaded perturbations are not covered by any augmentation.*

**White-box attack.** PGD (10 steps, L∞) on the 16 normalised frames through the four CLIP-based tools [@madry2018pgd]:

| ε (of 255) | Fakes flagged, direct / via H.264 file | Reals flagged, direct / via file |
|---|---|---|
| 0 | 92.5 / 90.0 % | 0 / 0 % |
| 2 | 0 / 57.5 % | 100 / 5 % |
| 4 | 0 / 37.5 % | 100 / 60 % |
| 8 | 0 / 17.5 % | 100 / 100 % |

(40 fakes, 20 reals.) As for image detectors [@carlini2020evading], an imperceptible perturbation flips every verdict when the
attacker controls the model input. Codec delivery removes part of the weakest attack, but at 8/255 it survives for 83 % of fakes,
and the attack was not optimised through the codec. The non-differentiable tools are not fooled but are too weak to carry the
fusion.

**Purification defence.** Scoring each window on four randomly purified copies (down-scale by 0.5–0.8 and back, JPEG at quality
40–70, light noise; logits averaged) restores 55 % fake recall against the 2–4/255 attack above when the attacker ignores the
defence, but an adaptive attacker that optimises through the random transforms (expectation over transformation
[@athalye2018obfuscated], straight-through JPEG gradient) brings fake recall to 5 % at 4/255 and flags 70 % of reals; the defence
also costs 7 points of clean balanced accuracy (86.0 → 79.0 %, 300 clips), because purification is itself a re-encoding (20 fakes,
10 reals attacked).

**Adversarial training.** We added PGD copies of 200 fake and 200 real training clips (ε of 2, 4 or 8/255, attacked against the
deployed model) and recomputed the attack against the retrained model. On direct input it still flips every verdict at 2/255.
Only the linear CLIP probe became robust (78 % of attacked fakes flagged, against 10 %); the intermediate-layer tools and the
temporal head did not. Attacked frames delivered as H.264 now lose their effect (97.5 % of fakes flagged at 8/255, against
17.5 %), but this attack does not optimise through the codec. The copies cost 0.7 points of balanced accuracy and raised new-source
false alarms from 5.9 to 7.4 % (Section 5.11). **RQ5:** robust to benign degradation, not to a white-box attacker, with input
purification or small-scale adversarial training.

### 5.6 Agent, retrieval and VLM (RQ2, RQ3)

**Table 4. Ablations, full split (2,671 clips, deployed model).**

| Configuration | AUC [95 % CI] | Balanced acc | Tool calls |
|---|---|---|---|
| Best single tool (synth_video) | 0.967 [0.961, 0.973] | 81.4 % | 1.0 |
| Tools only | 0.980 [0.976, 0.984] | 86.6 % | 7.0 |
| Tools only, two windows | 0.982 [0.978, 0.986] | 86.8 % | 9.3 |
| + case memory and retrieval | 0.982 [0.978, 0.986] | 86.7 % | 9.3 |
| Scripted agent | 0.979 [0.975, 0.983] | 86.5 % | 3.8 |

On a fixed 200-clip subset the LLM agent, the scripted agent and run-all all reach 90.0 % balanced accuracy (AUC 0.980–0.981),
with 3.8, 3.7 and 9.6 tool calls; the LLM agent takes 1.59 s per clip on a GPU against 0.02 s. Fusion beats the best single tool
with non-overlapping intervals (+5.4 points). **RQ2:** the agent comes within 0.3 point of run-all at 40 % of the calls, but the LLM
planner offers no accuracy benefit over rules. **RQ3:** retrieval changes no decision. On 24 queries written with the knowledge base,
every retriever saturates (recall@3 = 1.00). On the 380 distinct queries the agent actually issues for 2,671 clips, with relevance
fixed by a rule before looking at results, precision@3 is 0.99 for BM25, 0.64 for hybrid and 0.29 for dense retrieval: the
agent's queries are lists of tool names, which keyword matching handles and the small embedding model does not. The VLM
inspector (Qwen2.5-VL-3B) did not validate even as a weak signal: on 30 clips its anomaly count gave AUC 0.14 (95 % CI 0.03 to
0.28), inverted, reporting anomalies on 15 of 15 real clips and 4 of 15 fakes, so it is kept out of the fused probability. A larger model
(Qwen3-VL-4B) on the same clips is at chance (AUC 0.44, CI 0.26 to 0.64), and asking it directly for the likelihood of generation
gives 0.85–0.95 for every clip.

### 5.7 Out-of-scope and backbone checks

**Face swaps.** On five public pairs of a phone recording and the same recording with a generated face, the fused probability is
0.18–0.51 for the originals and 0.07–0.95 for the swaps; one swap and one original are flagged. As intended, the detector says
nothing about partial manipulation. **Fine-tuning.** Training the last 4 of 24 CLIP blocks (2 epochs) raises the CLIP model's AUC on
the split from 0.963 to 0.979 but not its balanced accuracy (82.6 % vs 83.9 % frozen), stays below the fusion (86.8 %, same seed)
and lowers external recall (Kling 75.5 %, Sora 74.5 %).

### 5.8 Reports (RQ4)

On two disjoint samples of 30 clips, Qwen3-4B wrote 117 and 111 claims about the deployed model's evidence. No claim was removed
for an invalid citation or a mismatched number; the guardrail removed 16 and 20 claims for universal quantifiers, wrong bindings,
qualifier mismatches and verdict wording. We labelled every claim by hand against its cited evidence (faithful, unsupported, wrong,
or overclaim). On a development set (reports of an earlier model, read while writing rules 5 and 6), the six rules let no
unfaithful claim through (0 of 96). **On the held-out sample, generated and labelled after the rules were frozen, 6 of 91 kept claims
are unfaithful (6.6 %; one-sided 95 % upper bound 13.8 %)**, against 11 of 99 (11.1 %) with the first four rules; the guardrail
removes 70 % of unfaithful claims and 6 faithful ones. What passes binds the clip score to a frame, calls 0.072 "moderate", or calls
a weak tool's score "strong evidence". We revised the rules on these misses and froze them before generating and labelling a third
sample of 30 clips: **3 of 97 kept claims are unfaithful (3.1 %; upper bound 8.8 %)**, and 81 % of unfaithful claims are removed.
The third sample also exposed a tool-name bug in the binding rule that removed seven faithful claims; we report the frozen-rule
numbers as the held-out result. RQ4 is partly answered: a small local LLM is numerically faithful, pattern rules remove most
semantic errors, and roughly one kept claim in thirty is still wrong in meaning.

**Structured claims.** Every remaining error is the LLM writing a sentence. In the deployed generator the LLM only selects a claim
kind (fusion, tool score, listed frames, tool comparison, window change, background) and the evidence it cites, and code renders
the sentence from the cited values; a selection that does not fit its kind is dropped. On a fourth held-out sample of 30 clips,
115 selections gave 92 kept claims, none unfaithful, at 5.8 s per report instead of 9.3 s. The price is expressiveness: the
findings restate tool scores by design.

### 5.9 Choosing fusion tools without held-out data

Selecting the fusion subset by nested leave-generator-group-out CV on the training scores kept five tools and gave 86.0 % (split)
and 96.5 % (LOGO), against 86.4 % and 96.5 % for all seven. A five-tool subset that scores 86.5 % on the split scores 95.6 % under
LOGO; picking it from the split would be tuning on the test set.

### 5.10 Whole-video scan and a production model

**Scan.** The verdict uses the first two 2 s windows. Scoring every window (60 clips per group, held out from the model) flags 58 of
60 clips that are real for 6 s and generated for 6 s, against 7 with the first windows only, at a cost of 5 % false alarms on real
clips (two consecutive windows required) and 20 % on cuts between two real clips, half of which is due to their re-encoding.

**Re-encoded real footage.** Adding recompressed and resampled copies of real training footage to training leaves the four-held-out
split unchanged (AUC 0.980 vs 0.982) and halves the effect of re-encoding held-out stock footage (flagged 28.7 % instead of
41.3 % after re-encoding, 19.3 % for both on the native files), at a cost of 9 points of recall on the never-seen Latte. In a
model trained on all 17 generators and 1,359 more stock clips, more native stock footage made re-encoding *worse* (+37 points);
the re-encoded copies bring this to +17 points, with 99.3 % balanced accuracy on the GenVideo test split and unchanged external
recall. The effect of encoding on real footage is reduced, not removed.

### 5.11 Augmentation against real-source shift

Can augmentation stand in for more real sources? We compared three recipes with a **matched baseline**, the deployed recipe
retrained on the current data, which adds 1,359 stock clips (half trained on). *Style* applies colour grading, sharpening, vignette
and H.264 at CRF 18–45 to a further sixth of the training rows; *style + re-encoded* adds the re-encoded real copies of Section
5.10; *adversarial* adds the PGD copies of Section 5.5. All runs are one seed of the four-held-out split.

**Table 5. Four generators held out, and false-positive rate (%) on a real source left out of training.**

| Recipe | Balanced acc | Latte recall | New-source FPR | Pexels unseen | Mixkit unseen | DAVIS unseen | SSv2 unseen |
|---|---|---|---|---|---|---|---|
| Deployed recipe, before the extra stock clips | 86.8 % | 42.8 % | 6.6 % | 53.1 | 56.5 | 28.9 | 16.0 |
| **Matched baseline** | **86.9 %** | **44.1 %** | **5.9 %** | **32.6** | **51.1** | **18.4** | **16.0** |
| + style | 85.6 % | 36.9 % | 6.0 % | 26.8 | 45.6 | 26.3 | 14.8 |
| + style + re-encoded | 85.1 % | 34.9 % | 6.7 % | 36.9 | 51.6 | 21.1 | 15.6 |
| + adversarial | 86.2 % | 41.6 % | 7.4 % | | | | |

The first row's new-source FPR is on a smaller real test set, because the extra clips also enlarged the Mixkit and Pexels held-out halves.

More real data moved unseen-source false alarms more than any augmentation: the extra stock clips cut an unseen Pexels from 53.1 to
32.6 % and an unseen DAVIS from 28.9 to 18.4 %. Style augmentation moved them both ways (−5.8 Pexels, −5.5 Mixkit, +7.9 DAVIS
points) and did not improve robustness to the twelve benign perturbations. Combining it with re-encoded copies gave the smallest
re-encoding effect (+16 points, against +22 for the deployed model and +29 for style alone) but returned unseen-source false alarms
to the baseline or above. Every recipe lowered Latte recall. None was adopted.

**Framing.** Re-framing the same clips with ffmpeg and scoring them with the deployed model (120 held-out fakes, 60 GenVideo reals,
60 new-source reals): a vertical crop or a pillarbox changes nothing, letterbox bars lower fake recall from 85.8 to 73.3 %, and real
footage from new sources is flagged at 23 % when placed over a blurred copy of itself (social-media vertical framing), 32 % at
144p and 47 % at 96p, against 8 % native. Very small or re-framed real video is outside what the detector has learned to call real.

## 6. Limitations

Unseen real sources remain the dominant failure: a source never seen in training can be flagged at 57 %, polished footage stays
at 18–23 % even when trained on, and eight real sources are not coverage of real-world footage. The same GenVideo test reals and
new-source held-out halves serve every fold. Appearance statistics alone reach AUC 0.77. The headline depends on the protocol
(96.5 % under LOGO, 86.4 % with four generators held out). LSOO, ablations, robustness, the attack and the probes are single runs,
several on small samples (60 + 30 attacked clips, 30 VLM clips, 3 × 30 reports, five face-swap pairs). Faithfulness labels come from
one annotator, and the knowledge base and authored retrieval queries were written by the authors. The detector is not
adversarially robust; input purification fails against an adaptive attacker, and adversarial training on 400 clips does not stop
the direct attack. Re-encoding real footage still moves its false-positive rate by about 17 points, and very low resolution or
social-media framing raises it to 23–47 %. The augmentation comparisons are single seeds. Not evaluated: face-swap datasets, audio, GenVidBench's real
videos, and generators released after the data was collected.

## 7. Conclusion

Frozen CLIP features with light heads, especially intermediate-layer features, detect fully AI-generated video well under
leave-one-generator-out evaluation and transfer to an independent benchmark; calibrated fusion improves on the best tool, and
recompression and noise augmentation make the fixed threshold robust to common degradations, though not to an attacker. The harder
problem is the real class. The detector learns what its training reals look like; diversity in the real training data is what
reduces false alarms on unfamiliar footage, and it transfers in part to sources never seen, but polished footage stays close to
the decision boundary. Augmentation is not a substitute: style, re-encoding and adversarial copies each traded one source's
false alarms for another's and cost recall on the hardest generator, while more real footage helped. A few known-real clips from a deployment domain fix the false-positive rate, and in doing so reveal where
the detector cannot separate the classes. Evaluations of AI-video detectors should report false-positive rates on real sources
held out from training, not only accuracy on held-out generators. The surrounding agentic machinery is functional but its measured
benefit is small: it saves tool calls without improving accuracy over rules, retrieval only serves the report, the VLM failed
validation, and pattern-based guardrails reduce but do not remove unfaithful free-text claims; letting code write the sentences
removes them at the cost of reports that only restate scores.

## Reproducibility

See the README: scripts, seeds, splits, environment variables and exact commands (`scripts/run_stage{1..9}.sh`). Raw outputs are
in `runs/`; the deployed model is released as v1.0.0; the full report is `docs/FINAL_REPORT.md`.

## References

Citation keys refer to `docs/references.bib`; every entry there was checked against the publisher or arXiv page.
