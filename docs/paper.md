# Fusing Frozen-Backbone Forensic Tools, Retrieval and a Local-LLM Agent to Detect Fully AI-Generated Video: An Evaluation Under Generator and Real-Source Shift

*Draft for submission. Authors: TBD. Code and configs: this repository. Dataset videos are not redistributed.*

## Abstract

We build and evaluate an agentic detector for fully AI-generated video that runs entirely on local models and a 6 GB GPU.
Forensic tools score a clip; a calibrated fusion classifier, never an LLM, produces the verdict; a local LLM agent chooses which
evidence to gather; retrieval supplies forensic context; and a local LLM writes a report whose claims must cite tool outputs.
Under a leave-one-generator-out protocol over 15 generators, fusion reaches 0.996 AUC and 96.5 % balanced accuracy at a fixed 0.5
threshold. When four generators are held out together, balanced accuracy falls to 88.2 % (AUC 0.983), largely because one generator
(Latte) is caught only 49 % of the time. The most consequential finding concerns the *real* class. Trained on the real clips of a
single collection (GenVideo), the detector called 96 % of Pexels stock footage and 34 % of Something-Something v2 phone clips fake.
Adding half of three new real sources to training reduces the false-positive rate on their held-out halves from 34.6 % to 8.3 %,
but a source left out of training stays nearly as badly calibrated as before (Pexels: 95.7 %). A controlled re-encoding experiment
rules out encoding history as the cause of either the Pexels or the Latte errors. Recompression and noise augmentation keep AUC at or
above 0.980 under twelve perturbations, five of them unseen. In ablations, fusion beats the best single tool, the LLM agent matches
run-all with fewer tool calls but does not outperform a hand-written rule policy, and retrieval adds no measurable accuracy. A VLM
inspector failed validation (AUC 0.07, inverted). A citation-and-number guardrail removed no claim for bad citations or numbers, but
a rule against universal quantifiers removed 13 % of the claims the LLM wrote. We report these as findings, not as
confirmation of the architecture.

## 1. Introduction

Text-to-video models now produce clips that are hard to tell from camera footage. Detectors trained on one set of generators often
fail on new ones, so generalisation across generators is the usual focus. We argue that generalisation across *real* sources matters
at least as much: a detector deployed on ordinary footage meets many more real clips than fake ones, so its false-positive rate on
unfamiliar real video decides whether it is usable. LLM-based systems are tempting for explanation, but language models are poor at
judging pixels. We therefore keep the detection signal in forensic models, and give the LLM, retrieval and agent layers narrower
jobs: choosing evidence, supplying context and explaining a verdict they cannot change.

**Research questions.** RQ1: does fusing complementary tools generalise to unseen generators better than the best single tool?
RQ2: does an LLM agent that chooses what to run beat a run-all pipeline and a rule policy? RQ3: does retrieval help? RQ4: can a small
local LLM write reports whose claims are traceable to evidence? RQ5: how robust is the system to recompression, resizing, cropping,
noise and unseen codecs? RQ6: does the detector generalise to real footage from sources it was not trained on?

**Contributions.** (i) A complete local pipeline with a shared tool interface, calibrated fusion that handles missing tools, an agent
with three policies, and a guardrailed report generator. (ii) An evaluation under generator shift that includes shortcut baselines.
(iii) A real-source evaluation with leave-one-real-source-out training, and a re-encoding swap experiment that separates encoding
history from content. (iv) Negative and null results for the agent, retrieval, VLM and report layers.

## 2. Method

**Normalised ingestion.** Every clip goes through the same pipeline: 16 frames at a fixed 8 fps, centre square crop, area resize to
256 px, and a common JPEG round trip. This removes frame rate, resolution, aspect ratio and codec as cues. A clip is scored on its
first 2 s window and, if long enough, a second window at 2 s; window scores are averaged in logit space.

**Tools.** Seven tools return a common result (id, score, confidence, evidence). Five read frozen CLIP ViT-L/14 features: a linear
probe on the final embedding (`clip_univfd`), a gradient-boosted model over embedding statistics (`synth_video`), a small
transformer over the frame sequence (`temporal_head`), and a linear probe and a transformer over CLS tokens from intermediate blocks
8, 12, 16, 20 and 24 (`ml_univfd`, `ml_head`). Two hand-crafted tools use optical-flow statistics and frequency spectra.

**Training augmentation.** One degraded copy for half of the GenVideo training clips (H.264 at two strengths, 0.5× downscale, crop,
double compression, low-resolution resample) and a Gaussian-noise + H.264 copy for a further sixth. Blur is deliberately excluded so
that it can serve as an unseen control. Copies and strengths are chosen deterministically from the clip id.

**Fusion.** Logistic regression over tool logits, one model per tool subset so skipped tools are handled exactly, fitted on
out-of-fold scores in which each group of generators is scored by tools that never saw it. The threshold is 0.5. We also tested
choosing the tool subset by nested cross-validation on the training out-of-fold scores (§4.6).

**Agent.** A LangGraph state machine. The agent escalates when the provisional probability is in [0.25, 0.75] or tools disagree by
more than 0.5. Actions are a fixed enum chosen by Qwen3-4B with schema-constrained decoding, falling back to a scripted policy on
invalid output. Baselines: run-all and the scripted policy.

**Retrieval.** 25 hand-written forensic chunks in embedded Qdrant (`bge-small-en-v1.5`) fused with BM25. A case memory stores
training-split embeddings of known fakes; maximum similarity is an optional fusion feature.

**Report and guardrail.** The verdict is filled by a template from the fusion output. Qwen3-4B writes claims; each must cite existing
evidence ids, each decimal must match the cited evidence, and claims with universal quantifiers are removed.

## 3. Experimental setup

**Data.** 17,323 clips: 12,015 from ten shards of the GenVideo mirror (6,053 real; ten generators), 2,733 from five modern generators
(Sora 2, Veo 3, Kling, Wan 2, HunyuanVideo), and 2,575 real clips from three sources disjoint from GenVideo's: Pexels stock footage
(575), HMDB51 (1,000) and Something-Something v2 (1,000). Each new-source clip is assigned by hash to a training half or a held-out
half (`test2`, 1,254 clips) that is never trained on.
**Protocols.** *Leave-one-generator-out (LOGO):* each of 15 generators is held out in turn; fusion is calibrated on inner
leave-generator-out scores. *System split:* Sora 2, Veo 3, Latte and Wan 2 are held out together, three seeds. Held-out fakes are
scored against held-out GenVideo test reals; new-source false-positive rates are reported separately on `test2`.
*Leave-one-real-source-out (LSOO):* one new source is removed from training entirely.
**Metrics:** AUC, balanced accuracy at 0.5 (mean of fake and real recall, since held-out sets are not balanced), false-positive
rate on real clips, ECE and 95 % bootstrap CIs. Nothing is tuned on held-out data.

## 4. Results

### 4.1 Detection under generator shift (RQ1)

**Table 1. LOGO, macro average over 15 generators (deployed model).**

| Tool | AUC | Balanced acc | ECE |
|---|---|---|---|
| clip_univfd | 0.987 | 93.8 % | 0.038 |
| synth_video | 0.992 | 94.2 % | 0.052 |
| temporal_head | 0.973 | 94.2 % | 0.043 |
| ml_univfd | 0.980 | 94.1 % | 0.040 |
| ml_head | 0.980 | 95.6 % | 0.031 |
| temporal | 0.750 | 68.5 % | 0.159 |
| frequency | 0.665 | 62.0 % | 0.162 |
| **Fusion** | **0.996** | **96.5 %** | **0.038** |
| Fusion, GenVideo reals only (augmented) | 0.998 | 97.2 % | 0.025 |
| Fusion, first system (CLIP final layer only) | 0.996 | 96.3 % | 0.032 |

Thirteen of 15 generators reach 97.4 to 99.4 %; cog reaches 94.9 % and Latte 70.7 %. Fusion improves on the best single tool by
0.9 point. Training on new real sources costs 0.7 point, nearly all of it on Latte.

**Table 2. System split (Sora 2, Veo 3, Latte, Wan 2 held out together; 3 seeds).**

| | AUC | Balanced acc | FPR, new real sources |
|---|---|---|---|
| synth_video | 0.973 | 83.3 ± 0.2 % | |
| temporal_head | 0.916 | 86.6 ± 0.1 % | |
| Fusion, first system | 0.986 | 89.0 ± 0.1 % | |
| Fusion, GenVideo reals only (augmented) | 0.991 | 90.8 ± 0.1 % | 34.6 % |
| **Fusion, deployed** | **0.983** | **88.2 ± 0.2 %** | **8.3 %** |

Per generator, fake recall is 100 % (Veo 3), 95 % (Wan 2), 91 % (Sora 2) and 49 % (Latte), with 1.1 % false alarms on GenVideo
reals. Latte makes up 39 % of the held-out fakes. RQ1 is supported: fusion beats every single tool in AUC and balanced accuracy.

*Figure 1: `docs/figures/logo_per_generator.png`.*

### 4.2 Shortcut controls

| Baseline (LOGO, GenVideo) | AUC | Balanced acc |
|---|---|---|
| Raw container metadata | 1.000 | 92.8 % |
| Low-level appearance of normalised frames | 0.797 | 72.3 % |
| Fusion (GenVideo reals only) | 0.998 | 97.2 % |

The metadata result shows that evaluation on native files would reward resolution and frame rate rather than detection. The second row
shows that normalisation does not remove all non-artifact signal; §4.3 shows the consequence.

### 4.3 Real footage from new sources (RQ6)

**Table 3. False-positive rate on held-out real clips (`test2`).**

| Training reals | Pexels | HMDB51 | SSv2 | All |
|---|---|---|---|---|
| GenVideo only | 95.0 % | 4.0 % | 34.2 % | 34.6 % |
| GenVideo + all three (deployed, 3 seeds) | 35.5 % | 0.4 % | 2.1 % | 8.3 % |
| GenVideo + all but Pexels | 95.7 % | 0.6 % | 2.6 % | 21.0 % |
| GenVideo + all but HMDB51 | 32.6 % | 6.0 % | 2.2 % | 10.0 % |
| GenVideo + all but SSv2 | 34.1 % | 0.4 % | 24.5 % | 16.8 % |

A detector trained on one collection's real clips learns that collection's look as "real": nearly all Pexels stock footage receives a
probability above 0.99. Training on a source repairs that source, but the LSOO rows show almost no transfer to a source left out.
**RQ6 is answered negatively** for this design: frozen CLIP features with light heads do not learn a source-independent notion of
real footage from four sources.

**Is it encoding history?** Latte clips are native 256 px at 8 fps, while GenVideo reals are downscaled from 640×360, and Pexels clips
are high-bitrate and high-resolution. We swapped encoding histories across classes (150 clips per condition): re-encoding GenVideo
reals like Latte left their false-positive rate at 0.7 %; re-encoding Sora 2 / Veo 3 / Wan 2 like Latte left recall at 97 %;
upscaling Latte to a real-like history lowered its recall from 62 % to 53 %; and re-encoding Pexels exactly like GenVideo reals still
left 81 % flagged. Both failures follow content, not encoding.

### 4.4 Robustness (RQ5)

On 160 held-out fakes and 160 reals, AUC stays between 0.980 and 0.994 under H.264 (CRF 28, 35), 0.5× resize, 80 % crop, noise,
double compression and five perturbations never seen in augmentation (blur, VP9, AV1, HEVC, colour/gamma). Fake recall at 0.5 is
lowest under CRF 35 (78.8 %) and double compression (80.0 %), against 46 % and 52 % for the same features without augmentation.
Noise augmentation raises noise recall from 87.5 % to 96.2 % without measurable cost elsewhere; recall on the unseen perturbations is
84 to 94 % (`docs/figures/robustness.png`).

### 4.5 Agent, retrieval and VLM (RQ2, RQ3)

**Table 3. Ablations, full split (2,671 clips, deployed model).**

| Configuration | AUC [95 % CI] | Balanced acc | Tool calls |
|---|---|---|---|
| Best single tool (synth_video) | 0.969 [0.963, 0.975] | 83.0 % | 1.0 |
| Tools only | 0.980 [0.976, 0.984] | 87.9 % | 7.0 |
| Tools only, two windows | 0.982 [0.978, 0.986] | 88.1 % | 9.3 |
| + case memory | 0.982 [0.978, 0.986] | 88.1 % | 9.3 |
| Scripted agent | 0.977 [0.973, 0.982] | 87.8 % | 3.8 |

On a fixed 200-clip subset the LLM agent and the scripted agent both reach 91.0 % balanced accuracy (AUC 0.980) using 3.8 and 3.6
tool calls; the LLM agent takes 1.56 s per clip on a GPU against 0.03 s. **RQ1** is supported: fusion beats the best single tool with
non-overlapping intervals (+5.1 points). **RQ2:** the agent comes close to run-all at 40 % of the calls, but the LLM planner offers no
accuracy benefit over rules. **RQ3:** retrieval and case memory add no measurable accuracy; our 24-query retrieval set is saturated
(recall@3 = 1.00 for dense, BM25 and hybrid) because the queries were written with the knowledge base. The VLM inspector
(Qwen2.5-VL-3B) did not validate as even a weak signal: on 30 clips its anomaly count gave AUC 0.07 (95 % CI 0.00 to 0.18), inverted,
flagging all 15 real clips and 3 of 15 fakes, so we keep it out of the fused probability.

### 4.6 Choosing fusion tools without held-out data

Selecting the fusion subset by nested leave-generator-group-out CV on the training scores kept five or six tools and gave 88.0 %
(split) and 96.4 % (LOGO), against 88.2 % and 96.5 % for all seven. An apparent one-point gain for a five-tool subset seen earlier on
held-out data does not survive a selection procedure that cannot see the test set.

### 4.7 Reports (RQ4)

On 30 clips Qwen3-4B wrote 116 claims about the deployed model's evidence. The guardrail removed none for invalid citations or
mismatched numbers, and 15 (12.9 %) for universal quantifiers such as "all frames" that the cited evidence does not cover; 101 remained.
The reports restate tool scores and add little interpretation. An automatic check of semantic direction produced mostly false
positives and was discarded, so semantic faithfulness is unmeasured. RQ4 is therefore only partly answered: a small local LLM stays
numerically faithful, but numeric and citation checks are not enough.

## 5. Limitations

Unseen real sources are the dominant failure: a source never seen in training can be flagged at 96 %, and four real sources are not
coverage of real-world footage. The same GenVideo test reals and new-source held-out halves serve every fold. Appearance statistics
alone reach AUC 0.80. The headline depends on the protocol (96.5 % under LOGO, 88.2 % with four generators held out). LOGO and LSOO
have no seed repeats. The knowledge base and retrieval queries are written by the authors. Not evaluated: adversarial attacks, face
swaps, audio, long videos (only the first 4 s are analysed), and the deferred datasets (GenVidBench, DeeperForensics-1.0,
FaceForensics++).

## 6. Conclusion

Frozen CLIP features with light heads, especially intermediate-layer features, detect fully AI-generated video well under
leave-one-generator-out evaluation, calibrated fusion improves on the best tool, and recompression and noise augmentation make the
fixed threshold robust to common degradations. The harder problem is the real class: the detector learns what its training reals look
like, flags most footage from an unfamiliar source, and does not transfer what it learns from one new source to another. Evaluations
of AI-video detectors should report false-positive rates on real sources held out from training, not only accuracy on held-out
generators. The surrounding agentic machinery is functional but its measured benefit is small: it saves tool calls, it does not improve
accuracy over rules, retrieval adds nothing measurable on this task, the VLM failed validation, and the report guardrail needed a
quantifier rule that numeric checks alone did not provide.

## Reproducibility

See the README: scripts, seeds, splits, environment variables and exact commands. Raw outputs are in `runs/`; the full report is
`docs/FINAL_REPORT.md`.
