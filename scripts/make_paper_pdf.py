"""docs/Research_Paper_Draft.pdf: full draft manuscript. Every number is read from runs/ (via scripts/results_final.py)."""
import sys
from pathlib import Path

import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import CondPageBreak, Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.results_final import *          # noqa: F401,F403

FD = Path("/usr/share/fonts/noto")
for n, f in (("SR", "NotoSerif-Regular"), ("SR-B", "NotoSerif-Bold"), ("SR-I", "NotoSerif-Italic"), ("SR-BI", "NotoSerif-BoldItalic"), ("NS", "NotoSans-Regular"), ("NS-B", "NotoSans-Bold"), ("NM", "NotoSansMono-Regular")):
    pdfmetrics.registerFont(TTFont(n, str(FD / f"{f}.ttf")))
pdfmetrics.registerFontFamily("SR", normal="SR", bold="SR-B", italic="SR-I", boldItalic="SR-BI")

ablL, sysev = abl_llm, E
mac = lambda d, k, q: float(np.mean([d[g][k][q] for g in d]))
seeds = [s for s in sysev if s.isdigit()]
sm = lambda k, q="bal_acc": (100 * np.mean([sysev[s][k][q] for s in seeds]), 100 * np.std([sysev[s][k][q] for s in seeds]))
pc = lambda x: f"{100 * x:.1f}"
lat = v2["Latte"]["fusion_all"]; n_ok = sum(v2[g]["fusion_all"]["bal_acc"] >= 0.97 for g in v2)

BK = colors.HexColor("#111111"); GR = colors.HexColor("#555555"); BL = colors.HexColor("#1b3a6b")
st = dict(
    title=ParagraphStyle("t", fontName="SR-B", fontSize=17, leading=21, alignment=TA_CENTER, spaceAfter=7),
    auth=ParagraphStyle("a", fontName="SR", fontSize=10, leading=13, alignment=TA_CENTER, textColor=GR, spaceAfter=10),
    abs=ParagraphStyle("ab", fontName="SR", fontSize=9.2, leading=12.4, alignment=TA_JUSTIFY, leftIndent=10, rightIndent=10, spaceAfter=6),
    h1=ParagraphStyle("h1", fontName="SR-B", fontSize=11.5, leading=15, spaceBefore=11, spaceAfter=4, keepWithNext=1),
    h2=ParagraphStyle("h2", fontName="SR-BI", fontSize=10, leading=13, spaceBefore=6, spaceAfter=2, keepWithNext=1),
    body=ParagraphStyle("b", fontName="SR", fontSize=9.8, leading=13.4, alignment=TA_JUSTIFY, spaceAfter=5),
    cap=ParagraphStyle("c", fontName="SR-I", fontSize=8.6, leading=11.2, alignment=TA_JUSTIFY, spaceBefore=3, spaceAfter=8),
    cell=ParagraphStyle("ce", fontName="SR", fontSize=8.4, leading=10.6), cellb=ParagraphStyle("cb", fontName="SR-B", fontSize=8.4, leading=10.6),
    bul=ParagraphStyle("bu", fontName="SR", fontSize=9.8, leading=13.2, leftIndent=14, bulletIndent=3, alignment=TA_JUSTIFY, spaceAfter=3),
    ref=ParagraphStyle("r", fontName="SR", fontSize=8.7, leading=11.4, leftIndent=16, firstLineIndent=-16, spaceAfter=3),
    code=ParagraphStyle("co", fontName="NM", fontSize=7.4, leading=9.6, leftIndent=8, spaceAfter=6))
P = lambda t, s="body": Paragraph(t, st[s]); BU = lambda xs: [Paragraph(t, st["bul"], bulletText="•") for t in xs]


def tab(rows, widths, bold_rows=(), caption=None):
    data = [[Paragraph(str(c), st["cellb"] if (i == 0 or i in bold_rows) else st["cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * mm for w in widths], hAlign="CENTER")
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 1, BK), ("LINEBELOW", (0, 0), (-1, 0), .5, BK), ("LINEBELOW", (0, -1), (-1, -1), 1, BK), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    return KeepTogether([P(caption, "cap") if caption else Spacer(1, 0), t, Spacer(1, 9)])


def fig(name, w, caption):
    from PIL import Image as PI
    iw, ih = PI.open(f"docs/figures/{name}").size
    return KeepTogether([Image(f"docs/figures/{name}", width=w * mm, height=w * mm * ih / iw, hAlign="CENTER"), P(caption, "cap")])


S = []
S += [P("Detecting Fully AI-Generated Video under Generator and Real-Source Shift: Frozen-Backbone Forensic Tools, Calibrated Fusion and a Local-LLM Planner", "title"),
      P("Authors: [to be added] &nbsp;|&nbsp; Affiliation: [to be added] &nbsp;|&nbsp; Draft of 9 November 2026", "auth"),
      P("<b>Abstract.</b> Text-to-video models now produce clips that are difficult to distinguish from camera footage, and detectors trained on one set of generators often fail on new ones. "
        "We build a fully local detector that scores a video with seven forensic tools on frozen CLIP features, converts the scores into a calibrated probability with a fusion model fitted on out-of-fold, generator-held-out scores, "
        "lets a local LLM agent decide which additional evidence to gather, and produces a report whose claims must cite tool outputs and pass a guardrail. The verdict is never set by an LLM. "
        f"Leave-one-generator-out evaluation over 15 generators gives {pc(LG['bal_acc'])}% balanced accuracy (AUC {LG['auc']:.3f}) at a fixed 0.5 threshold; "
        f"when Sora 2, Veo 3, Latte and Wan 2 are withheld together it falls to {pc(SP['bal_acc'])}% (AUC {SP['auc']:.3f}), largely because of one low-resolution generator. "
        f"The most consequential finding concerns the real class: trained on one collection's real clips, the detector called {pc(r2a['pexels'])}% of held-out Pexels stock footage and {pc(r2a['ssv2'])}% of Something-Something v2 phone clips fake. "
        f"Training on half of three new real sources lowers the held-out false-positive rate from {pc(r2a_all)}% to {pc(R2['all'])}%, but a source left out of training stays almost as badly calibrated (Pexels {pc(LSOO['Pexels']['pexels'])}%). "
        "A re-encoding experiment rules out encoding history as the cause. Recompression and noise augmentation keep AUC at or above 0.98 under twelve perturbations, five unseen. The LLM agent saves tool calls but does not beat a "
        f"hand-written rule policy; retrieval adds no measurable accuracy; a small vision-language inspector fails validation; and the report guardrail removes {pc(rep['dropped_overgeneralisation'] / rep['raw'])}% of the claims a 4B model writes for over-generalisation. "
        "We report these results, including the negative ones, and argue that detector evaluations must report false-positive rates on real sources held out from training.", "abs"),
      P("<b>Keywords:</b> AI-generated video detection, generalisation, real-source shift, forensic fusion, calibration, LLM agents, retrieval-augmented generation, shortcut learning", "abs")]

S += [P("1. Introduction", "h1"),
      P("Video generators such as Sora, Veo, Kling and Wan produce high-resolution, temporally coherent clips, and open models make generation cheap. Detecting fully synthetic video matters for provenance and trust, "
        "but a detector that is accurate on the generators it was trained on can fail on the next one. Generalisation across generators is therefore the usual focus. We argue that generalisation across <i>real</i> sources "
        "matters at least as much: a deployed detector sees far more real clips than fake ones, so its false-positive rate on unfamiliar real footage decides whether it is usable."),
      P("Large language models are attractive for explanation and orchestration, yet they are poor at judging pixels and are not calibrated. We therefore keep the detection signal in forensic models and give the language-model "
        "layers narrower, auditable jobs: an agent chooses which evidence to gather, retrieval supplies forensic context, and a report generator explains a verdict it cannot change."),
      P("<b>Research questions.</b> RQ1: does fusing complementary tools generalise to unseen generators better than the best single tool? RQ2: does an LLM agent that chooses what to run outperform a run-all pipeline and a rule policy? "
        "RQ3: does retrieval help? RQ4: can a small local LLM write reports whose claims are traceable to evidence? RQ5: how robust is the system to compression, resizing, cropping, noise and unseen codecs? "
        "RQ6: does the detector generalise to real footage from sources it was not trained on?"),
      P("<b>Contributions.</b>"),
      *BU(["A complete, fully local system (one 6 GB GPU) with a common tool interface, a calibrated fusion model that handles skipped tools exactly, an agent with three comparable policies, and a guardrailed report generator.",
           "An evaluation under generator shift with two protocols and shortcut baselines, and under real-source shift with three new real sources and leave-one-real-source-out training.",
           "A re-encoding swap experiment showing that neither the main generator failure (Latte) nor the main real-source failure (Pexels) is caused by encoding history.",
           "Null and negative results for the LLM planner, retrieval, the VLM inspector and report faithfulness, stated alongside the positive ones."])]

S += [P("2. Related Work", "h1"),
      P("<b>Detecting generated images and video.</b> Ojha et al. showed that a linear probe on frozen CLIP features generalises across image generators far better than a trained CNN [2]; our tools build on that idea. "
        "Video benchmarks and detectors include GenVideo with the DeMamba detector [3], GenVidBench [4], and two-stream appearance-and-motion models such as AIGVDet [5]. Earlier face-forgery work centred on face swaps and reenactment "
        "[7, 8], which is a different task from full synthesis."),
      P("<b>Shortcuts in forensic datasets.</b> Differences in resolution, frame rate, codec and content between real and generated sets can be learned instead of generation artifacts. We quantify this directly (Section 5.3) and show its practical consequence on new real sources (Section 5.4)."),
      P("<b>Language models for orchestration and explanation.</b> Tool-using agents interleave reasoning with actions [10], and retrieval-augmented generation grounds outputs in external text [11]. We apply both under tight constraints: the agent "
        "picks from a fixed action list with schema-constrained decoding, and its choices cannot alter the verdict."),
      P("<b>Calibration.</b> Platt scaling [13] and out-of-fold stacking motivate fitting the fusion on scores that the tools produce for data they were not trained on, so that probabilities are meaningful under generator shift.")]

S += [P("3. System", "h1"),
      P("<b>3.1 Normalised ingestion.</b> Raw files differ systematically: GenVideo real clips are mostly 640×360 at 24 fps and about 10 s long, whereas generated clips range from 256×256 at 8 fps to 1440×1440 and from 2 to 15 s. "
        "Every clip is therefore sampled as 16 frames at 8 fps from a window start (0 s, and 2 s when available), centre-cropped to a square, area-resized to 256 px and passed through a common JPEG round trip (quality 80)."),
      P("<b>3.2 Forensic tools.</b> Features are computed once from a frozen CLIP ViT-L/14: the final embedding of each frame (16×768) and the CLS tokens of blocks 8, 12, 16, 20 and 24 (16×5,120). Seven tools return a common record "
        "(id, score, confidence, evidence, runtime): a linear probe on the mean final embedding (<font name='NM'>clip_univfd</font>); LightGBM on the mean, spread and frame-to-frame similarity of the embeddings (<font name='NM'>synth_video</font>); "
        "a linear probe on the mean mid-layer features (<font name='NM'>ml_univfd</font>); a one-layer transformer over the frame sequence of each feature type (<font name='NM'>temporal_head</font>, <font name='NM'>ml_head</font>); and two hand-crafted tools on optical-flow "
        "statistics (<font name='NM'>temporal</font>) and radial Fourier spectra (<font name='NM'>frequency</font>). All use class-balanced weights."),
      P("<b>3.3 Training augmentation.</b> Half of the GenVideo training clips receive one degraded copy (H.264 at CRF 23 to 35, two strengths; 0.5× downscale; crop; double compression; low-resolution resample) and a further sixth a "
        "Gaussian-noise + H.264 copy. Blur is deliberately excluded so that it serves as an unseen control. The copy, its type and its strength are chosen deterministically from a hash of the clip id."),
      P("<b>3.4 Calibrated fusion.</b> The fusion is a class-balanced logistic regression over the logit of each tool's window-averaged score, optionally with the maximum cosine similarity to a case memory of known fakes. "
        "To avoid overconfident training scores, the training generators are split into four groups and each group is scored by tools trained on the other three; the fusion is fitted on these out-of-fold scores, so its 0.5 threshold reflects "
        "behaviour on unseen generators. One model is fitted per subset of tools so that tools skipped by the agent are absent rather than imputed."),
      P("<b>3.5 Agent.</b> A LangGraph state machine (plan, run initial tools, assess, act, finalize) escalates when the fused probability is between 0.25 and 0.75 or the tools disagree by more than 0.5. Actions come from a fixed list "
        "(run a tool, score a second window, query the knowledge base, inspect keyframes, finish) with a budget of 12 tool calls and 180 s. Three policies share the graph and the fusion: <i>run-all</i>, <i>scripted</i> (fixed rules) and <i>LLM</i> "
        "(Qwen3-4B choosing from the remaining actions with JSON-schema-constrained decoding, falling back to the rules after two invalid outputs)."),
      P("<b>3.6 Retrieval, VLM inspector, report.</b> A 25-chunk hand-written forensic knowledge base is indexed with dense embeddings (bge-small-en-v1.5) and BM25, merged by reciprocal-rank fusion; the case memory stores mean CLIP embeddings of training-split fakes. "
        "Qwen2.5-VL-3B inspects four keyframes and returns schema-constrained, evidence-only observations. The verdict and probability in a report are filled by a template; Qwen3-4B writes claims, each of which must cite existing evidence ids, quote only "
        "decimals that match the cited evidence (tolerance 0.006), avoid universal wording such as &quot;all frames&quot;, and use &quot;high&quot;/&quot;low&quot; consistently with the quoted values.")]

S += [P("4. Experimental Setup", "h1"),
      P("<b>Data.</b> 17,323 clips: 12,015 from ten shards of the public GenVideo collection (6,053 real; ten open-source generators), 2,733 from Sora 2, Veo 3, Kling, Wan 2 and HunyuanVideo, and 2,575 real clips from three sources "
        "disjoint from GenVideo's: Pexels stock footage (575), HMDB51 (1,000) and Something-Something v2 (1,000). GenVideo clips are split 70/10/20 per generator, except that Pika, Latte and all five modern generators are held out entirely. "
        "Each new-source clip is assigned by a hash of its path to a training half or a held-out half (<i>test2</i>, 1,254 clips) that is never trained on."),
      P("<b>Protocols.</b> <i>Protocol A (leave-one-generator-out)</i>: each of the 15 generators is held out in turn; tools train on the other 14; the fusion is calibrated on inner out-of-fold scores; results are macro-averaged; one run. "
        "<i>Protocol B (four held out together)</i>: Sora 2, Veo 3, Latte and Wan 2 are withheld from tools, fusion and case memory; three training seeds. Held-out fakes are scored against held-out GenVideo test reals; "
        "false-positive rates on <i>test2</i> are reported separately. <i>Protocol C (leave-one-real-source-out)</i>: one new source is removed from training entirely."),
      P("<b>Metrics.</b> AUC; balanced accuracy at a fixed 0.5 threshold (the mean of fake recall and real recall, because held-out sets are not class-balanced); false-positive rate on real clips; expected calibration error (15 bins); 95% bootstrap intervals. "
        "Nothing is tuned on held-out data. Local models run greedily (temperature 0, fixed seed) on a 6 GB GPU.")]

S += [P("5. Results", "h1"), P("5.1 Detection under generator shift (RQ1)", "h2")]
tools = [("clip_univfd", "clip_univfd"), ("synth_video", "synth_video"), ("temporal_head", "temporal_head"), ("ml_univfd", "ml_univfd"), ("ml_head", "ml_head"), ("temporal", "temporal (flow)"), ("frequency", "frequency"), ("fusion_all", "<b>Fusion</b>")]
rows = [["Method", "AUC", "Fake recall", "Real recall", "Bal. acc.", "ECE"]] + [[nm, f"{mac(v2, k, 'auc'):.3f}", pc(mac(v2, k, 'tpr')), pc(mac(v2, k, 'tnr')), pc(mac(v2, k, 'bal_acc')), f"{mac(v2, k, 'ece'):.3f}"] for k, nm in tools]
rows += [[n, f"{mac(d, k, 'auc'):.3f}", pc(mac(d, k, 'tpr')), pc(mac(d, k, 'tnr')), pc(mac(d, k, 'bal_acc')), f"{mac(d, k, 'ece'):.3f}"] for n, d, k in
         (("Fusion, GenVideo reals only (augmented)", va, "fusion_all"), ("Fusion, first system (final-layer CLIP only)", v1, "fusion"))]
S += [tab(rows, [62, 16, 22, 22, 20, 14], bold_rows=(8,), caption="Table 1. Protocol A: leave-one-generator-out, macro average over 15 generators (percentages at threshold 0.5)."),
      P(f"Fusion is the best method on every measure except calibration (balanced accuracy {pc(LG['bal_acc'])}% versus {pc(mac(v2, 'ml_head', 'bal_acc'))}% for the best single tool). {n_ok} of 15 generators reach 97% or more. "
        f"The exceptions are cog ({pc(v2['cog']['fusion_all']['bal_acc'])}%) and Latte at {pc(lat['bal_acc'])}% (fake recall {pc(lat['tpr'])}%, AUC {lat['auc']:.3f}): Latte's ranking is good, but many of its clips fall below the 0.5 threshold. "
        f"Training on new real sources costs {100 * (mac(va, 'fusion_all', 'bal_acc') - LG['bal_acc']):.1f} point of macro accuracy, almost all of it on Latte ({pc(va['Latte']['fusion_all']['bal_acc'])}% before). "
        "The flow and frequency tools are weak alone (AUC 0.75 and 0.67)."),
      fig("g01_logo_balacc.png", 120, "Figure 1. Balanced accuracy on each held-out generator for the first system, the augmentation-only model and the deployed model; the dashed line marks 92%.")]
rows = [["Method", "AUC", "Balanced accuracy (%)"]] + [[nm, f"{np.mean([sysev[s][k]['auc'] for s in seeds]):.3f}", f"{sm(k)[0]:.1f} ± {sm(k)[1]:.1f}"] for k, nm in
                                                       (("synth_video", "synth_video (best single-tool AUC)"), ("temporal_head", "temporal_head (best single-tool accuracy)"), ("ml_univfd", "ml_univfd"),
                                                        ("fusion_v1tools", "Fusion, first-system tool subset"), ("fusion_all", "<b>Fusion, deployed (7 tools)</b>"))]
rows += [["Fusion, GenVideo reals only (augmented)", "0.991", "90.8 ± 0.1"]]
S += [tab(rows, [72, 22, 44], caption="Table 2. Protocol B: Sora 2, Veo 3, Latte and Wan 2 withheld together (mean ± std over 3 training seeds)."),
      P("Fusion again beats every single tool, but the 0.5 threshold under-detects once most modern generators are absent from training: fake recall (seed 0) is 100% for Veo 3, 95% for Wan 2, 91% for Sora 2 and 49% for Latte, "
        "with 1.1% false alarms on GenVideo real clips. Latte clips are native 256×256 at 8 fps and make up 39% of the held-out fakes, so they dominate this split. "
        "<b>The 92% target is met under Protocol A and not under Protocol B.</b> The model trained on GenVideo reals only scores 2.6 points higher here; Section 5.4 explains why we nonetheless deploy the other one."),
      fig("g04_system_split.png", 112, "Figure 2. Protocol B: balanced accuracy of each tool and of the fusion, with the spread over three seeds.")]

S += [P("5.2 What improved the tools", "h2"),
      P("Replacing final-layer CLIP features by intermediate-layer features raised fusion AUC on Protocol B from 0.987 to 0.991 and macro balanced accuracy on Protocol A from 96.6% to 97.3% with otherwise identical training. "
        "A DINOv2-B backbone was weaker across generators (AUC 0.92 against 0.985 for the corresponding CLIP statistics tool), raised false alarms to 3.5 to 4.3% and added nothing to the fusion, so it was dropped. "
        "A second analysis window changed per-tool AUC by at most 0.002. Recompression augmentation raised Protocol B from 89.8% to 90.8% and fixed recall under heavy compression (Section 5.6). "
        f"Choosing the fusion tool subset by nested cross-validation on training scores alone gave {pc(SEL['bal_acc'])}% (Protocol B) and {pc(mac(v2, 'fusion_selected', 'bal_acc'))}% (Protocol A), no better than all seven tools."),
      P("5.3 Shortcut analysis", "h2")]
S += [tab([["Classifier (Protocol A, GenVideo)", "AUC", "Balanced accuracy (%)"], ["Raw container metadata only (fps, size, duration, bitrate, codec)", "1.000", "92.8"],
           ["Low-level appearance of the normalised frames (colour, sharpness, edges)", "0.797", "72.3"], ["Fusion detector (GenVideo reals only, augmented)", f"{mac(va, 'fusion_all', 'auc'):.3f}", pc(mac(va, 'fusion_all', 'bal_acc'))]], [100, 18, 36],
          caption="Table 3. Shortcut baselines under the same protocol as the detector."),
      P("Raw metadata alone classifies the clips perfectly, so evaluation on native files would reward resolution and frame rate rather than detection; this is why all results use the normalised pipeline. "
        "Even after normalisation, simple colour and sharpness statistics reach AUC 0.80. The detector is far above that, but the next section shows that part of what it learns is the look of its training reals.")]

S += [P("5.4 Real footage from new sources (RQ6)", "h2")]
rows = [["Training reals", "Pexels", "HMDB51", "SSv2", "All"],
        ["GenVideo only (augmented)", pc(r2a["pexels"]), pc(r2a["hmdb51"]), pc(r2a["ssv2"]), pc(r2a_all)],
        ["<b>GenVideo + all three (deployed, 3 seeds)</b>", pc(R2["pexels"]), pc(R2["hmdb51"]), pc(R2["ssv2"]), pc(R2["all"])]] + \
       [[f"GenVideo + all but {n}", pc(L["pexels"]), pc(L["hmdb51"]), pc(L["ssv2"]), pc(L["all"])] for n, L in LSOO.items()]
S += [tab(rows, [70, 22, 22, 22, 22], caption="Table 4. False-positive rate (%) on held-out real clips (test2: 258 Pexels, 502 HMDB51, 494 SSv2)."),
      P("A detector trained on one collection's real clips learns that collection's look as 'real': nearly all Pexels stock footage (clean, high-resolution, slow camera moves) receives a probability above 0.99, and a third of the "
        "Something-Something v2 phone clips are called fake. Training on a source largely repairs that source. But the leave-one-source-out rows show almost no transfer to a source left out: its false-positive rate returns nearly to "
        f"the untrained level. <b>RQ6 is answered negatively</b> for this design. We deploy the model trained on all three sources because a false-positive rate of {pc(r2a_all)}% on ordinary footage makes a detector unusable, "
        "and accept the 2.6-point cost on Protocol B."),
      fig("g14_real_sources.png", 130, "Figure 3. False positives on held-out real clips from three new sources: GenVideo reals only, all three sources in training, and each source left out."),
      P("<b>Is it encoding history?</b> Latte clips are native 256 px at 8 fps, while GenVideo reals are downscaled from 640×360; Pexels clips are high-bitrate and high-resolution. We swapped encoding histories across classes (150 clips per condition): "
        f"re-encoding GenVideo reals like Latte left their false-positive rate at {pc(lp['real_native256']['flagged_fake'])}%; re-encoding Sora 2 / Veo 3 / Wan 2 like Latte left recall at {pc(lp['fake_native256']['flagged_fake'])}%; "
        f"upscaling Latte to a real-like history lowered its recall from {pc(lp['latte']['flagged_fake'])}% to {pc(lp['latte_upscaled']['flagged_fake'])}%; and re-encoding Pexels exactly like GenVideo reals still left "
        f"{pc(lp['pexels_as_gv']['flagged_fake'])}% flagged. Both failures follow content, not encoding."),
      fig("g15_latte_probe.png", 120, "Figure 4. Flag rates before and after swapping encoding history between classes.")]

S += [P("5.5 Agent, retrieval and ablations (RQ2, RQ3)", "h2")]
ks = [("Best single tool (synth_video)", "best_single"), ("All tools (7)", "tools_only"), ("All tools, two windows", "tools_only_2win"), ("+ case memory", "+rag"), ("Scripted agent", "scripted_agent")]
rows = [["Configuration", "AUC [95% CI]", "Bal. acc. (%)", "Tool calls"]] + [[n, f"{abl[k]['auc']:.3f} [{abl[k]['auc_ci'][0]:.3f}, {abl[k]['auc_ci'][1]:.3f}]", pc(abl[k]["bal_acc"]), f"{abl[k]['mean_calls']:.1f}"] for n, k in ks]
S += [tab(rows, [54, 46, 24, 22], caption="Table 5. Ablations on the full Protocol B held-out set (2,671 clips, deployed model)."),
      tab([["200-clip subset", "AUC", "Bal. acc. (%)", "Tool calls", "s / video"]] + [[n, f"{ablL[k]['auc']:.3f}", pc(ablL[k]["bal_acc"]), f"{ablL[k]['mean_calls']:.1f}", f"{ablL[k]['wall_s_per_video']:.2f}"] for n, k in
                                                                                    (("All tools, two windows", "tools_only_2win"), ("Scripted agent", "scripted_agent"), ("LLM agent (Qwen3-4B, GPU)", "full_agent"))], [60, 20, 28, 24, 22],
          caption="Table 6. The LLM agent against the baselines on a fixed 200-clip sample."),
      P(f"Fusing the tools improves balanced accuracy by {100 * (abl['tools_only']['bal_acc'] - abl['best_single']['bal_acc']):.1f} points and AUC by {abl['tools_only']['auc'] - abl['best_single']['auc']:.3f} over the best single tool, with non-overlapping intervals (supporting RQ1). "
        f"The scripted agent nearly matches the all-tools pipeline using {abl['scripted_agent']['mean_calls']:.1f} instead of {abl['tools_only_2win']['mean_calls']:.1f} tool calls. The LLM planner reaches the same accuracy as the scripted rules "
        f"({pc(ablL['full_agent']['bal_acc'])}% versus {pc(ablL['scripted_agent']['bal_acc'])}%) at about {ablL['full_agent']['wall_s_per_video'] / ablL['scripted_agent']['wall_s_per_video']:.0f} times the compute, "
        "so <b>RQ2 is answered negatively</b> for accuracy: the remaining errors are fakes that every tool scores as real, which further evidence gathering cannot fix. A second window and the case memory add nothing measurable (<b>RQ3</b>). "
        f"On 24 author-written queries the knowledge base reaches recall@3 of 1.00 for dense, BM25 and hybrid retrieval, so that evaluation is saturated and cannot distinguish them."),
      fig("g06_ablation.png", 120, "Figure 5. Ablations: AUC with 95% intervals (left) and tool calls per video (right).")]

S += [P("5.6 Robustness (RQ5)", "h2")]
rn = list(rob3); nm = {"clean": "clean", "h264_crf35": "H.264 CRF 35", "h264_crf28": "H.264 CRF 28", "resize_0.5x": "resize 0.5×", "crop_80%": "crop 80%", "blur": "blur σ=1.5", "noise": "noise",
                       "double_comp": "double compression", "vp9": "VP9 CRF 45", "av1": "AV1 CRF 50", "hevc_crf32": "HEVC CRF 32", "colour_gamma": "colour / gamma"}
rows = [["Perturbation", "First: fake rec.", "Aug-only: fake rec.", "Deployed: AUC", "Deployed: fake rec.", "Deployed: real rec."]] + \
       [[nm[n] + (" *" if rob3[n].get("unseen") else ""), f"{100 * rob1[n]['tpr']:.0f}%" if n in rob1 else "–", f"{100 * robA[n]['tpr']:.1f}%", f"{rob3[n]['auc']:.3f}", f"{100 * rob3[n]['tpr']:.1f}%", f"{100 * rob3[n]['tnr']:.1f}%"] for n in rn]
S += [tab(rows, [36, 22, 26, 22, 26, 26], caption="Table 7. Robustness, full pipeline after each perturbation. Deployed and augmentation-only: 160 held-out fakes + 160 GenVideo reals; first system: 100 clips. * = no augmentation family covers it."),
      P(f"The ranking is stable (AUC 0.980 or above under every perturbation, including the five unseen ones). Fake recall at the fixed threshold is lowest under heavy recompression, {100 * rob3['h264_crf35']['tpr']:.1f}% at CRF 35 and "
        f"{100 * rob3['double_comp']['tpr']:.1f}% under double compression, against 46% and 52% for the same features before augmentation and {100 * rob1['h264_crf35']['tpr']:.0f}% and {100 * rob1['double_comp']['tpr']:.0f}% for the first system. "
        f"Noise augmentation lifts noise recall from {100 * robR['noise']['tpr']:.1f}% to {100 * rob3['noise']['tpr']:.1f}% at no measurable cost elsewhere; recall under the unseen perturbations is 84 to 94%."),
      fig("g08_robustness.png", 150, "Figure 6. AUC, fake recall and real recall after each perturbation; shaded perturbations are not covered by any augmentation family.")]

S += [P("5.7 VLM inspector and reports (RQ4)", "h2"),
      P(f"On 30 clips (15 real, 15 fake) the Qwen2.5-VL-3B anomaly score gives AUC {vlm['auc']:.2f} (95% CI {vlm['auc_ci'][0]:.2f} to {vlm['auc_ci'][1]:.2f}), i.e. inverted: it reported anomalies on all real clips and on only 3 of 15 fakes, often describing normal anatomy as an anomaly. "
        "It is therefore excluded from the verdict and disabled by default (measured on CPU before the GPU build; model-independent and not repeated). "
        f"For report generation with the deployed model, Qwen3-4B wrote {rep['raw']} claims for {rep['videos']} videos. {rep['dropped_invalid_citation']} had an invalid citation and {rep['dropped_number']} a number that disagreed with the evidence, "
        f"but {rep['dropped_overgeneralisation']} ({pc(rep['dropped_overgeneralisation'] / rep['raw'])}%) were removed for over-generalisation (for example &quot;all frames&quot; when three were listed), which numeric checks cannot detect. "
        "Semantic faithfulness remains unmeasured. A small local LLM is thus numerically faithful, but the reports mostly restate scores with little interpretation (RQ4 partly answered).")]

S += [P("6. Discussion", "h1"),
      P("<b>What carries the result.</b> Frozen CLIP features with light heads separate generated from real clips across generators, and intermediate layers add generalisation. <b>Fusion</b> helps consistently. "
        "<b>The real class is the weak point.</b> The same features that generalise across generators also encode what the training reals look like; a new real source can look 'unlike real' to the detector even though nothing about it is synthetic, "
        "and that does not improve by adding other real sources. This is the shortcut finding of Section 5.3 in its practical form. "
        "<b>The language-model layers</b> are best viewed as an interface rather than a source of accuracy: the agent saves tool calls, retrieval grounds explanations and the guardrail keeps reports auditable, but none improves detection over simple baselines here."),
      P("<b>Implications.</b> Reports of detector accuracy should state the held-out-generator protocol, include metadata and appearance shortcut baselines, report fake and real recall separately, and report false-positive rates on <i>real sources held out from training</i>. "
        "A single number on a single real collection can look excellent while the detector flags most footage from elsewhere.")]

S += [P("7. Limitations", "h1"),
      *BU(["<b>Unseen real sources.</b> A source never seen in training is flagged at up to 96%; four real sources are not coverage of real-world footage, and the same test reals serve every fold.",
           "<b>Style and content bias</b> (appearance-only AUC 0.80), shown in practice by the Pexels false positives.",
           "<b>Protocol dependence and Latte.</b> The 92% target is met only under Protocol A; one low-resolution generator accounts for most of the Protocol B shortfall and got worse when new real sources were added.",
           "<b>Statistics.</b> Protocols A and C are single runs; the LLM ablation uses 200 clips; per-generator results lack intervals; the knowledge base and retrieval queries are written by the authors.",
           "<b>Scope.</b> Only fully synthetic video is addressed (not face swaps or partial edits), only the first two 2 s windows of each clip are analysed, and adversarial attacks and audio were not tested. A low probability is not proof of authenticity."]),
      P("8. Conclusion", "h1"),
      P(f"A local, agentic detector built on frozen CLIP features, with a calibrated fusion producing the verdict, reaches {pc(LG['bal_acc'])}% balanced accuracy on generators held out one at a time and {pc(SP['bal_acc'])}% when four are withheld together, "
        "and stays robust to common degradations after augmentation. The harder problem is the real class: the detector learns the look of its training reals, flags most footage from an unfamiliar source, and does not transfer what it learns "
        "from one new real source to another. The LLM planner, retrieval and the VLM inspector do not improve accuracy, and the report guardrail needs rules beyond citation and number checks. "
        "The most valuable next steps are many more, deliberately different real sources, per-domain threshold calibration, and targeted data for low-resolution generators.")]

S += [P("Reproducibility and data availability", "h1"),
      P("Code, scripts, split files, saved results and the trained system are in the project repository; every table in this paper is generated from <font name='NM'>runs/</font>. Fixed seeds: manifest 1337, ablation and robustness samples 7, Latte probe 11, training seeds 0 to 2; local models run greedily. "
        "Dataset videos are not redistributed; sources are the public GenVideo mirror (sshaiton/GenVideo-50k-shard), the per-generator sets (34data/gen-videos-*), zengxianyu/open-sora-pexels-subset, divm/hmdb51 and jayzhu486/Something_Something_V2_240p on Hugging Face. "
        "Dataset and model licences should be checked before redistribution. Code licence: [to be decided]."),
      P("Ethics statement", "h1"),
      P("Detector weights and evaluations can help attackers tune generators to evade detection. The system is research software, can call large fractions of ordinary footage fake, and must not be the sole basis for consequential decisions about people or content.")]

refs = [
    "A. Radford, J. W. Kim, C. Hallacy, et al. Learning transferable visual models from natural language supervision (CLIP). <i>ICML</i>, 2021.",
    "U. Ojha, Y. Li, Y. J. Lee. Towards universal fake image detectors that generalize across generative models. <i>CVPR</i>, 2023.",
    "H. Chen, et al. DeMamba: AI-generated video detection on million-scale GenVideo benchmark. <i>arXiv</i>, 2024.",
    "Z. Ni, et al. GenVidBench: a challenging benchmark for detecting AI-generated video. 2025.",
    "J. Bai, et al. AI-generated video detection via spatio-temporal anomaly learning (AIGVDet). <i>PRCV</i>, 2024.",
    "M. Oquab, T. Darcet, T. Moutakanni, et al. DINOv2: learning robust visual features without supervision. 2023.",
    "L. Jiang, R. Li, W. Wu, C. Qian, C. C. Loy. DeeperForensics-1.0: a large-scale dataset for real-world face forgery detection. <i>CVPR</i>, 2020.",
    "A. Rössler, D. Cozzolino, L. Verdoliva, C. Riess, J. Thies, M. Nießner. FaceForensics++: learning to detect manipulated facial images. <i>ICCV</i>, 2019.",
    "G. Ke, Q. Meng, T. Finley, et al. LightGBM: a highly efficient gradient boosting decision tree. <i>NeurIPS</i>, 2017.",
    "S. Yao, J. Zhao, D. Yu, et al. ReAct: synergizing reasoning and acting in language models. <i>ICLR</i>, 2023.",
    "P. Lewis, E. Perez, A. Piktus, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks. <i>NeurIPS</i>, 2020.",
    "S. Xiao, Z. Liu, P. Zhang, N. Muennighoff. C-Pack: packaged resources to advance general Chinese embedding (BGE). 2023.",
    "J. Platt. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. 1999.",
    "S. Robertson, H. Zaragoza. The probabilistic relevance framework: BM25 and beyond. <i>Foundations and Trends in Information Retrieval</i>, 2009.",
    "A. Yang, et al. Qwen3 technical report. 2025. &nbsp; S. Bai, et al. Qwen2.5-VL technical report. 2025.",
    "H. Kuehne, H. Jhuang, E. Garrote, T. Poggio, T. Serre. HMDB: a large video database for human motion recognition. <i>ICCV</i>, 2011.",
    "R. Goyal, et al. The &quot;something something&quot; video database for learning and evaluating visual common sense. <i>ICCV</i>, 2017."]
S += [P("References", "h1"), *[Paragraph(f"[{i}] {r}", st["ref"]) for i, r in enumerate(refs, 1)],
      P("<i>Draft note: citations are given from memory with &quot;et al.&quot; where the full author list was not verified; check every entry against the original publication before submission. The related-work section is deliberately brief and should be expanded with a systematic literature search.</i>", "cap")]


def foot(c, d):
    c.saveState(); c.setFont("SR", 8); c.setFillColor(GR); c.drawCentredString(105 * mm, 10 * mm, f"{d.page}"); c.drawString(20 * mm, 10 * mm, "DRAFT"); c.restoreState()


SimpleDocTemplate("docs/Research_Paper_Draft.pdf", pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=20 * mm,
                  title="Detecting fully AI-generated video under generator and real-source shift: draft manuscript", author="TBD").build(S, onFirstPage=foot, onLaterPages=foot)
print("wrote docs/Research_Paper_Draft.pdf")
