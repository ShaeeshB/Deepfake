# Final Report: Agentic Detection of Fully AI-Generated Video

Project report, 9 November 2026 (supersedes the 1 November version). Companion documents: [README.md](../README.md) (how to run
and cite), [paper.md](paper.md) (paper draft). Raw numbers: `runs/*.json`; logs: `runs/logs/`.

## 1. Executive summary

We built the architecture from the project plan, scoped to **fully AI-generated video**, running entirely on local models
and a single 6 GB GPU: forensic tools, a calibrated fusion model that produces the verdict, a LangGraph agent with a local
LLM planner, retrieval (a forensic knowledge base and a case memory), a VLM inspector, and a cited report generator with a
guardrail. It has a CLI and a Gradio demo.

**Accuracy against the 92 % target (deployed model).**

| Protocol | AUC | Balanced accuracy | Target met? |
|---|---|---|---|
| Leave-one-generator-out, 15 generators, macro average | **0.996** | **96.5 %** | **Yes** |
| Four generators held out together (Sora 2, Veo 3, Latte, Wan 2), 3 seeds | 0.983 | **88.2 %** (± 0.2) | **No** |
| Real clips from three non-GenVideo sources (held-out halves) | | false-positive rate **8.3 %** (Pexels 35.5 %) | — |

All three are on held-out data at a fixed 0.5 threshold, with nothing tuned on held-out data. The split misses the target
because of **one generator, Latte** (49 % of its fakes caught); Veo 3, Wan 2 and Sora 2 are caught at 100, 95 and 91 %.

**What changed since the 1 November report.** Recompression and noise augmentation were completed and deployed, which fixed the
collapse of fake recall under heavy compression (46–52 % → 79–80 %). We then tested the biggest open risk, a single real-video
source, with three new real sources. It was real: trained on GenVideo reals only, the detector called **96 % of Pexels stock
footage and 34 % of Something-Something v2 phone clips fake**. Training on half of each new source cut the new-source
false-positive rate from 34.6 % to 8.3 %, at a cost of 2.6 points on the four-generator split (mostly Latte). A real source left
out of training stays almost as badly calibrated as before. Two hypotheses were tested and rejected: that Latte is missed because
of its resampling history, and that a nested-CV choice of fusion tools would help.

**Honest one-paragraph assessment.** Frozen CLIP features detect fully generated video well across generators, but much of what
they learn is "looks like the training reals", not "was captured by a camera"; the new-source experiment shows this directly, and
it is now the main limitation. On the split, fusion beats every single tool: AUC 0.983 against 0.973 for the best-ranking tool
(`synth_video`), and balanced accuracy 88.2 % against 86.6 % for the best-thresholded one (`temporal_head`). The agentic
layers work but earn little: the LLM planner matches a hand-written rule policy, retrieval adds nothing measurable, and the VLM did
not validate (inverted AUC 0.07). The report guardrail is numerically faithful but needed an extra rule against over-generalisation.

## 2. What was asked, and what was delivered

| Request | Delivered |
|---|---|
| Full README | [README.md](../README.md), rewritten for the final system and results |
| "Build the entire system" | All architecture components implemented and evaluated (§3), except the items in §6 |
| Final accuracy of at least 92 % | Met under leave-one-generator-out (96.5 %); **not** met on the four-generator split (88.2 %) |
| Install CUDA and use the GPU | User-space CUDA 13.4 toolkit; llama.cpp rebuilt with CUDA; LLM and VLM on the GPU |
| Improve the system | Multi-layer CLIP tools, second window, recompression and noise augmentation, new real sources (§4.4) |
| Next steps 1–6 (9 November) | (1) second real source + FPR (§4.5); (2) Latte diagnostic (§4.6); (3) noise augmentation, unseen codecs, 320-clip robustness (§4.7); (4) nested-CV tool selection (§4.4); (5) ablations, reports, figures and documents rerun on the deployed model; (6) repository under git |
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
output; no LLM can change it.

**Training data.** GenVideo training clips; the training halves of Pexels, HMDB51 and Something-Something v2 reals; one
recompression / resampling copy for half of the GenVideo training clips and a noise + H.264 copy for a further sixth.

**Agent.** LangGraph state machine with three policies (run-all, scripted, local-LLM). Escalates when the probability is in
[0.25, 0.75] or the tools disagree; chooses actions from a fixed enum with JSON-schema-constrained decoding; falls back to the
scripted policy on invalid output; budget 12 calls and 180 s.

**Retrieval.** 25-chunk hand-written forensic knowledge base (embedded Qdrant, `bge-small`, BM25, reciprocal-rank fusion) and a
case memory built from training-split fakes only.

**Report.** Template fills the verdict and probability; Qwen3-4B writes claims; the guardrail requires valid citations, matching
numbers and no universal quantifiers.

**Models and hardware.** Qwen3-4B (agent and report) and Qwen2.5-VL-3B (VLM), 4-bit GGUF, on a 6 GB RTX 3060 laptop GPU, one
local model in VRAM at a time. Agent about 1.7 s per clip; report about 7.5 s.

## 4. Results

### 4.1 Leave-one-generator-out (the headline protocol)

Fifteen generators, each held out in turn; tools trained on the other fourteen; fusion calibrated on inner
leave-generator-out scores; scored against GenVideo test reals.

| System | AUC | Fake recall | Real recall | Balanced acc | ECE |
|---|---|---|---|---|---|
| Best single tool, deployed (`ml_head`) | 0.980 | 92.2 % | 98.9 % | 95.6 % | 0.031 |
| **Fusion, deployed** | **0.996** | **94.5 %** | **98.5 %** | **96.5 %** | **0.038** |
| Fusion, augmentation-only (GenVideo reals) | 0.998 | 96.4 % | 98.1 % | 97.2 % | 0.025 |
| Fusion, improved, no augmentation | 0.998 | 96.3 % | 98.4 % | 97.3 % | 0.025 |
| Fusion, first system | 0.996 | 95.1 % | 97.5 % | 96.3 % | 0.032 |

Thirteen of fifteen generators are at 97.4 to 99.4 %; cog 94.9 %. **Latte: 70.7 %** (augmentation-only 79.2 %, first system
75.8 %). The 0.7-point drop from adding new real sources is almost all Latte (−8.5) and cog (−1.7). Averaged over the 15 folds,
the false-positive rate on the new-source held-out reals is 7.2 %.

### 4.2 Four generators held out together (3 seeds)

| System | AUC | Balanced acc | New-source FPR |
|---|---|---|---|
| **Fusion, deployed** | **0.983** | **88.2 ± 0.2 %** | **8.3 %** |
| Fusion, + new reals, no noise augmentation | 0.983 | 88.1 ± 0.1 % | 8.8 % |
| Fusion, augmentation-only | 0.991 | 90.8 ± 0.1 % | 34.6 % |
| Fusion, improved, no augmentation | 0.991 | 89.8 ± 0.1 % | 29.3 % |
| Fusion, first system | 0.986 | 89.0 ± 0.1 % | |
| Best single tool, deployed (`temporal_head`) | 0.916 | 86.6 ± 0.1 % | |

Per generator, fake recall at 0.5 (seed 0, deployed): Veo 3 100 %, Wan 2 95.3 %, Sora 2 91.4 %, **Latte 49.0 %**; false alarms on
GenVideo test reals 1.1 %. Latte is 596 clips, 39 % of the held-out fakes, so it dominates the split.

### 4.3 Shortcut checks

| Baseline (same LOGO protocol) | AUC | Balanced acc |
|---|---|---|
| Raw container metadata only | **1.000** | 92.8 % |
| Low-level appearance of normalised frames only | 0.797 | 72.3 % |
| Fusion detector (augmentation-only) | 0.998 | 97.2 % |

Raw metadata separates real from fake perfectly, so the normalised protocol is mandatory. Appearance statistics still reach
AUC 0.80, so part of the separability is style or content rather than generation artifacts; §4.5 confirms that this matters.
(GenVideo only; not rerun on the deployed model.)

### 4.4 What was tried to improve the system

| Change | Outcome |
|---|---|
| Second backbone (DINOv2-B) | **Dropped.** Weaker across generators (AUC 0.92 vs 0.985), more false positives (3.5 to 4.3 %), no fusion gain |
| Second analysis window (2 s) | Negligible: +0.001 to +0.002 AUC per tool; fusion unchanged |
| Intermediate-layer CLIP features | **Kept.** Fusion AUC 0.987 → 0.991 on the split; LOGO 96.6 → 97.3 % |
| Recompression augmentation | **Kept.** Heavy-compression fake recall 46–52 % → 72–80 %; split 89.8 → 90.8 % |
| Noise augmentation (blur kept unseen) | **Kept.** Noise recall 87.5 → 96.2 %; nothing else measurably changed |
| New real sources in training | **Kept.** New-source FPR 34.6 → 8.3 %; split 90.8 → 88.2 %, LOGO 97.2 → 96.5 % |
| Fusion tools chosen by nested CV (no held-out data) | **Not adopted.** 88.0 % vs 88.2 % (split), 96.4 % vs 96.5 % (LOGO) |

### 4.5 Real video from new sources

False-positive rate on the held-out (`test2`) halves of three non-GenVideo real sources: Pexels (258 clips), HMDB51 (502),
Something-Something v2 (494).

| Model | Pexels | HMDB51 | SSv2 | All |
|---|---|---|---|---|
| Augmentation-only (none seen) | 95.0 % | 4.0 % | 34.2 % | 34.6 % |
| **Deployed** (all seen, 3 seeds) | **35.5 %** | **0.4 %** | **2.1 %** | **8.3 %** |
| Trained without Pexels | 95.7 % | 0.6 % | 2.6 % | 21.0 % |
| Trained without HMDB51 | 32.6 % | 6.0 % | 2.2 % | 10.0 % |
| Trained without SSv2 | 34.1 % | 0.4 % | 24.5 % | 16.8 % |

Training on a source fixes most of that source's false alarms, but leaving a source out returns its rate nearly to the untrained
level. The detector does not learn a general notion of "real camera footage" from three sources. Pexels, clean high-resolution
stock video, is still flagged at 36 % after training on 317 of its clips.

### 4.6 Why Latte is missed

Latte clips are native 256×256 at 8 fps; GenVideo reals are downscaled from 640×360. If the detector keyed on this resampling
history, swapping the history should move the scores. It does not (150 clips per condition): reals re-encoded like Latte stay at
0.7 % flagged, other held-out fakes re-encoded like Latte stay at 97 % caught, and Latte upscaled to a real-like history is caught
*less* often (62 → 53 %). Re-encoding Pexels exactly like GenVideo reals still leaves 81 % flagged. Both failures are about content,
not encoding. The earlier hypothesis is withdrawn.

### 4.7 Robustness (RQ5)

160 held-out fakes (40 per generator) and 160 GenVideo test reals, full pipeline after perturbation; deployed model.
* = never seen in augmentation.

| Perturbation | AUC | Fake recall | Real recall |
|---|---|---|---|
| clean | 0.988 | 89.4 % | 98.1 % |
| H.264 CRF 28 | 0.984 | 83.8 % | 98.1 % |
| H.264 CRF 35 | 0.980 | 78.8 % | 98.1 % |
| resize 0.5× | 0.990 | 91.9 % | 98.1 % |
| crop 80 % | 0.983 | 87.5 % | 95.6 % |
| double compression | 0.985 | 80.0 % | 98.1 % |
| noise | 0.994 | 96.2 % | 96.2 % |
| blur * | 0.988 | 91.2 % | 97.5 % |
| VP9 CRF 45 * | 0.984 | 84.4 % | 98.1 % |
| AV1 CRF 50 * | 0.990 | 93.8 % | 98.1 % |
| HEVC CRF 32 * | 0.990 | 93.8 % | 97.5 % |
| colour / gamma * | 0.989 | 86.9 % | 98.1 % |

AUC stays at 0.980 or above everywhere. Heavy H.264 and double compression still cost about ten points of recall at the fixed
threshold, but far less than before augmentation (46 and 52 %). The previously reported fall in noise recall after augmentation
(92 → 78 % on 100 clips) did not reproduce on 320 clips (90.6 %) and was sampling noise.

### 4.8 Ablations (full held-out split, 2,671 clips, deployed model)

| Configuration | AUC [95 % CI] | Balanced acc | Tool calls |
|---|---|---|---|
| Best single tool (`synth_video`) | 0.969 [0.963, 0.975] | 83.0 % | 1.0 |
| Tools only (7 tools) | 0.980 [0.976, 0.984] | 87.9 % | 7.0 |
| Tools only, two windows | 0.982 [0.978, 0.986] | 88.1 % | 9.3 |
| + case memory | 0.982 [0.978, 0.986] | 88.1 % | 9.3 |
| Scripted agent | 0.977 [0.973, 0.982] | 87.8 % | 3.8 |

On a 200-clip subset, the LLM agent (AUC 0.980, 91.0 %, 3.8 calls, 1.56 s per clip) matches the scripted agent (AUC 0.980, 91.0 %,
3.6 calls, 0.03 s); run-all reaches 91.5 % with 9.6 calls. Answers to the research questions:

- **RQ1 (does fusion beat the best single tool on unseen generators?)** Yes: +0.013 AUC and +5.1 points of balanced accuracy over
  `synth_video` on the split (intervals do not overlap); +0.9 point over the best tool (`ml_head`) in LOGO.
- **RQ2 (does an LLM agent beat run-all and scripted rules?)** It nearly matches run-all accuracy with 40 % of the tool calls, but
  **does not beat the scripted rules** (identical accuracy, about 50× slower).
- **RQ3 (does retrieval help?)** No measurable accuracy gain. Retrieval quality is unmeasured in any meaningful way (§4.9).

### 4.9 Retrieval, VLM and reports (RQ3, RQ4)

- **Retrieval.** 24 queries written by the authors with the knowledge base: recall@3 is 1.00 for dense, BM25 and hybrid; BM25
  reaches recall@1 of 1.00. The set is saturated and cannot discriminate between retrievers.
- **VLM inspector.** On 30 clips its anomaly score gives **AUC 0.07** (95 % CI 0.00 to 0.18): it flagged all 15 real clips and only
  3 of 15 fakes, often describing "normal anatomy" as an anomaly. It is kept out of the fused probability, is off by default and
  must not be presented as evidence. (Model-independent; measured on CPU before the GPU build and not rerun.)
- **Reports (deployed model).** 116 claims on 30 clips. None had invalid citations or mismatched numbers; **15 (12.9 %) were removed
  for over-generalisation** ("all frames" when only three frames were listed); 101 remained, 7.7 s per report. The reports restate
  tool scores with little interpretation. Semantic faithfulness is unmeasured: a keyword check for direction errors gave mostly
  false positives and was discarded.

## 5. Engineering notes

- **GPU.** No root and no CUDA compiler were available. A user-space CUDA 13.4 toolkit and gcc 14 were installed with micromamba
  (`~/tools/mm`) and llama.cpp was rebuilt against them. The LLM agent went from 7.8 s to 1.7 s per clip.
- **Memory.** Two heavy jobs at once exhausted the 15 GB of RAM and killed both (twice). Augmented training first needed 9.6 GB;
  it now streams feature chunks (bit-identical results) and peaks at 7.7–9.0 GB. Run one job at a time.
- **Network.** About 0.2 to 1 MB/s throughout; this, not compute, dominated the schedule. One Hugging Face shard needed
  `HF_HUB_DISABLE_XET=1` to download.
- **Credentials.** A Hugging Face token pasted in chat was used only as an environment variable and never written to a file;
  it should be revoked.
- **Bugs found and fixed during evaluation.** A knowledge-base parser that loaded one chunk of 25 (a first report run was
  invalidated and rerun); a shortcut in the first synthetic model (resolution / frame rate / letterbox) removed by normalisation;
  processes killed by a `pgrep` pattern matching its own shell.
- **Tests.** 37 unit tests pass: 17 from the earlier face-swap phase and 20 for the synthetic track (metrics, normalisation,
  knowledge-base parsing, guardrail rules, templated verdict, agent control flow, generator-disjoint splits). The trained models, the
  augmentation and real-source scripts, and the LLM prompts are not unit tested.

## 6. Not implemented or not completed

Face, audio, AV-sync and provenance tools (out of scope); Grad-CAM (replaced by a per-frame timeline); cross-encoder reranker
(replaced by BM25 fusion); VLM features in fusion (VLM failed validation); 4 s windows; FastAPI, job queue and Docker; the deferred
datasets (GenVidBench, DeeperForensics-1.0, FaceForensics++) and therefore the face-swap control; unit tests for the training,
augmentation and real-source scripts.

## 7. Limitations that bound every claim

1. **Unseen real sources.** A real source never seen in training is flagged at up to 96 % (Pexels). Three sources are not coverage.
2. **Style and content bias** (appearance-only AUC 0.80; the Pexels errors survive re-encoding).
3. **Protocol dependence:** 96.5 % (LOGO) vs 88.2 % (four held out). Latte is the consistent failure and got worse with new reals.
4. **Reused test reals** in every fold (1,159 GenVideo, 1,254 new-source).
5. **Single LOGO run**, no seed repeats; the system split has 3 seeds; LSOO is one seed.
6. **Agent and retrieval contributions are small or null;** the VLM failed.
7. **Authored knowledge base and queries;** optimistic retrieval numbers.
8. Not tested: adversarial attacks, face swaps, audio, content after about 4 s, native files.

## 8. Recommended next steps (in order of value)

1. **More real-video diversity**, chosen to be unlike the current four sources (broadcast, drone, screen recordings, smartphone
   HDR, film), with leave-one-source-out reporting as the standard metric. This is now the binding constraint.
2. Calibrate per deployment domain: a small labelled sample of the target footage, used only to set the threshold.
3. Latte-like generators: collect more short, low-resolution, low-motion fakes so the detector does not learn "small and static
   means real".
4. Repeat LOGO and LSOO with several seeds and add per-generator intervals.
5. Replace the LLM planner with the scripted policy, or give it a decision it can influence (for example, flagging out-of-distribution
   footage, which is exactly the Pexels failure).
6. Add a semantic faithfulness check for reports, or constrain the LLM to interpretation only.
7. Drop the VLM from the paper's claims unless a larger model validates.

## 9. Deliverables

| Item | Location |
|---|---|
| Code | `deepfake/`, `scripts/` (git repository) |
| Trained system | `models/system2.joblib` (deployed); `system2_aug`, `system2_real2`, `system2_noaug` (comparisons); `models/system.joblib` (first system) |
| Local LLMs | `models/llm/` (not committed) |
| Results | `runs/*.json`, logs in `runs/logs/`, sample reports in `runs/reports2/`, earlier ablations in `runs/archive_pre_final/` |
| Figures | `docs/figures/logo_per_generator.png`, `docs/figures/robustness.png`, `docs/figures/g*.png` |
| Knowledge base | `docs/kb/chunks.md` |
| Paper draft | `docs/paper.md` (placeholders: author names, licence) |
| PDFs | `docs/Final_Report.pdf`, `Research_Paper_Draft.pdf`, `Presentation_Report.pdf`, `Graphs.pdf`, `Limitations.pdf`, `References_and_Data.pdf`, `Architecture_Explained.pdf` |
| README | `README.md` |
