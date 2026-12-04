"""Build docs/Final_Report.pdf from the measured results (runs/*.json via scripts/results_final.py) and the narrative in docs/FINAL_REPORT.md."""
import json
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon

FD = Path("/usr/share/fonts/noto")
for name, f in (("NS", "NotoSans-Regular"), ("NS-B", "NotoSans-Bold"), ("NS-I", "NotoSans-Italic"), ("NS-BI", "NotoSans-BoldItalic"),
                ("NM", "NotoSansMono-Regular")):
    pdfmetrics.registerFont(TTFont(name, str(FD / f"{f}.ttf")))
pdfmetrics.registerFontFamily("NS", normal="NS", bold="NS-B", italic="NS-I", boldItalic="NS-BI")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.results_final import *          # noqa: F401,F403  (v1, v2, va, vn, LG, SP, R2, LSOO, lp, rob*, abl*, rep, vlm, ret, ...)

OUT = Path("docs/Final_Report.pdf")

NAVY, BLUE, LIGHT, GREY, RED, GREEN = colors.HexColor("#1b2a41"), colors.HexColor("#2f5f9e"), colors.HexColor("#eef3f9"), colors.HexColor("#5b6573"), colors.HexColor("#b03a2e"), colors.HexColor("#1e7a4f")
S = dict(
    body=ParagraphStyle("body", fontName="NS", fontSize=9.4, leading=13.2, spaceAfter=5, alignment=TA_LEFT),
    h1=ParagraphStyle("h1", fontName="NS-B", fontSize=15, leading=19, textColor=NAVY, spaceBefore=14, spaceAfter=7, keepWithNext=1),
    h2=ParagraphStyle("h2", fontName="NS-B", fontSize=11.2, leading=15, textColor=BLUE, spaceBefore=9, spaceAfter=4, keepWithNext=1),
    cell=ParagraphStyle("cell", fontName="NS", fontSize=8.2, leading=10.4),
    cellb=ParagraphStyle("cellb", fontName="NS-B", fontSize=8.2, leading=10.4),
    head=ParagraphStyle("head", fontName="NS-B", fontSize=8.2, leading=10.4, textColor=colors.white),
    note=ParagraphStyle("note", fontName="NS-I", fontSize=8, leading=10.5, textColor=GREY, spaceAfter=6),
    bullet=ParagraphStyle("bullet", fontName="NS", fontSize=9.4, leading=13, leftIndent=13, bulletIndent=2, spaceAfter=2.5),
    code=ParagraphStyle("code", fontName="NM", fontSize=7.6, leading=9.8, textColor=NAVY, backColor=LIGHT, borderPadding=4, spaceAfter=7, leftIndent=3),
    title=ParagraphStyle("title", fontName="NS-B", fontSize=26, leading=31, textColor=NAVY, spaceAfter=8),
    sub=ParagraphStyle("sub", fontName="NS", fontSize=13, leading=18, textColor=GREY, spaceAfter=16),
)
P = lambda t, s="body": Paragraph(t, S[s])
B = lambda items: [Paragraph(t, S["bullet"], bulletText="•") for t in items]
pct = lambda x: f"{100 * x:.1f} %"


def table(rows, widths, head=True, bold_last=False, zebra=True, align_num=True):
    data = [[Paragraph(str(c), S["head"] if (head and i == 0) else (S["cellb"] if (bold_last and i == len(rows) - 1) else S["cell"])) for c in r]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1 if head else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#d5dbe3")),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5)]
    if head: st += [("BACKGROUND", (0, 0), (-1, 0), NAVY)]
    if zebra: st += [("BACKGROUND", (0, i), (-1, i), LIGHT) for i in range(2 if head else 1, len(rows), 2)]
    t.setStyle(TableStyle(st)); return t


def callout(text, color=BLUE):
    t = Table([[Paragraph(text, S["body"])]], colWidths=[174 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("LINEBEFORE", (0, 0), (0, -1), 3, color), ("LEFTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return t


def flow():
    d = Drawing(174 * mm, 62 * mm); W = 174 * mm
    def box(x, y, w, h, text, fill=LIGHT, bold=False):
        d.add(Rect(x, y, w, h, rx=3, ry=3, fillColor=fill, strokeColor=BLUE, strokeWidth=0.8))
        for k, line in enumerate(text.split("\n")):
            d.add(String(x + w / 2, y + h / 2 + (len(text.split("\n")) - 1) * 4 - k * 8.5 - 3, line, textAnchor="middle", fontName="NS-B" if (bold and k == 0) else "NS", fontSize=7.4, fillColor=NAVY))
    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=GREY, strokeWidth=0.9)); d.add(Polygon([x2, y2, x2 - 3 if x2 > x1 else x2 + 3, y2 + 2.5, x2 - 3 if x2 > x1 else x2 + 3, y2 - 2.5], fillColor=GREY, strokeColor=GREY))
    bw, bh = 38 * mm, 13 * mm
    box(0, 46 * mm, 26 * mm, bh, "Video"); arrow(26 * mm, 52.5 * mm, 34 * mm, 52.5 * mm)
    box(34 * mm, 46 * mm, 46 * mm, bh, "Ingestion\nnormalised frames, windows", bold=True); arrow(80 * mm, 52.5 * mm, 88 * mm, 52.5 * mm)
    box(88 * mm, 46 * mm, 86 * mm, bh, "Agent (LangGraph)\nrun-all | scripted | local-LLM planner", fill=colors.HexColor("#dce8f7"), bold=True)
    xs = [0, 44 * mm, 88 * mm, 132 * mm]; labels = ["Forensic tools\n7 tools, scores + evidence", "VLM inspector\nevidence only (failed)", "Knowledge base\nBM25 retrieval (RAG)", "Case memory\nknown synthetic videos"]
    for x, l in zip(xs, labels):
        box(x, 22 * mm, 42 * mm, bh, l); arrow(131 * mm, 46 * mm, x + 21 * mm, 35 * mm)
    box(34 * mm, 0, 62 * mm, bh, "Fusion = verdict\ncalibrated probability", fill=colors.HexColor("#dce8f7"), bold=True)
    box(104 * mm, 0, 70 * mm, bh, "Report (Qwen3-4B)\ncited claims + guardrail"); arrow(96 * mm, 6.5 * mm, 104 * mm, 6.5 * mm)
    arrow(21 * mm, 22 * mm, 55 * mm, 13 * mm); arrow(153 * mm, 22 * mm, 85 * mm, 13 * mm)
    return d


def footer(c, doc):
    c.saveState(); c.setFont("NS", 7.5); c.setFillColor(GREY)
    c.drawString(18 * mm, 10 * mm, "Agentic detection of fully AI-generated video: final report"); c.drawRightString(192 * mm, 10 * mm, f"Page {doc.page}")
    c.setStrokeColor(colors.HexColor("#d5dbe3")); c.line(18 * mm, 14 * mm, 192 * mm, 14 * mm); c.restoreState()


NM8 = [k for k in SRC8 if k != "all"]
CALS = CAL["sources"]
ext_rng = f"{100 * min(EXT.values()):.1f} to {100 * max(EXT.values()):.1f} %"
diag = {k: LSOO[NAMES[k]][k] for k in NM8}


def pexels_probe_sentence():
    a, b = lp["pexels"]["flagged_fake"], lp["pexels_as_gv"]["flagged_fake"]
    if b > a + 0.05:
        return (f"Re-encoding held-out Pexels reals exactly like GenVideo reals raises the flagged share from {pct(a)} to {pct(b)}: the encoding history of "
                "real footage does move its score, so part of the stock-footage problem is quality and resolution, not only content.")
    if b < a - 0.05:
        return (f"Re-encoding held-out Pexels reals exactly like GenVideo reals lowers the flagged share from {pct(a)} to {pct(b)}: part of the "
                "stock-footage problem is encoding history.")
    return f"Re-encoding held-out Pexels reals exactly like GenVideo reals leaves the flagged share about unchanged ({pct(a)} to {pct(b)})."


s = []
# ---------------------------------------------------------------- title
s += [Spacer(1, 28 * mm), P("Agentic Detection of Fully AI-Generated Video", "title"),
      P("Final project report: forensic tools, calibrated fusion, retrieval and a local-LLM agent, evaluated under generator and real-source shift", "sub"),
      P("4 December 2026: release v1.0, the work on its limitations and the stage 7–9 experiments (supersedes 10 November) &nbsp;|&nbsp; Local models only, one 6 GB GPU &nbsp;|&nbsp; Authors: TBD", "note"), Spacer(1, 8 * mm),
      callout(f"<b>Headline (deployed model).</b> Leave-one-generator-out balanced accuracy <b>{pct(LG['bal_acc'])} ± {100 * LG_std:.1f}</b> (AUC {LG['auc']:.3f}) over 16 "
              f"generators, each held out from training, 3 seeds: the 92 % target is <b>met</b>. Holding out four generators together (Sora 2, Veo 3, Latte, Wan 2) it is "
              f"<b>{pct(SP['bal_acc'])} ± {100 * SP['std']:.1f}</b> (AUC {SP['auc']:.3f}): the target is <b>not met</b>, because of one generator, Latte. Fakes from a "
              f"separate benchmark (GenVidBench), never trained on, are caught at {ext_rng}."),
      Spacer(1, 4 * mm),
      callout(f"<b>The main open problem is real video from unfamiliar sources.</b> Trained on GenVideo reals only, the detector called {pct(r2a['pexels'])} of Pexels stock "
              f"footage fake. Trained on half of eight different real sources, it flags <b>{pct(R2['all'])}</b> of their held-out halves, but polished footage stays hard "
              f"(stock and curated video {pct(min(R2['pexels'], R2['mixkit'], R2['davis']))} to {pct(max(R2['pexels'], R2['mixkit'], R2['davis']))}) and a source never seen "
              f"in training can be flagged at up to {pct(max(diag.values()))}. Twenty known-real clips of a new domain bring it to about 5 %, at a large recall cost "
              "exactly where the domain looks synthetic.", RED),
      Spacer(1, 4 * mm),
      callout("<b>What this document is.</b> A complete account of what was built, how it was tested, what the numbers do and do not show, "
              "what failed, and what remains. Tables are generated from the saved result files in <font name='NM'>runs/</font>.", GREEN),
      PageBreak()]

# ---------------------------------------------------------------- 1
s += [P("1. Executive summary", "h1"),
      P("We built the architecture from the project plan, scoped to <b>fully AI-generated video</b>, running entirely on local models and a "
        "single 6 GB GPU: forensic tools, a calibrated fusion model that produces the verdict, a LangGraph agent with a local LLM planner, "
        "retrieval (a forensic knowledge base and a case memory), a VLM inspector, and a cited report generator with a guardrail. "
        "It ships as a Python package with a command line, an HTTP API, a Docker image, a Gradio demo and a released model."),
      table([["Protocol", "AUC", "Result", "92 % target met?"],
             ["Leave-one-generator-out, 16 generators, macro average, 3 seeds", f"{LG['auc']:.3f}", f"{pct(LG['bal_acc'])} ± {100 * LG_std:.1f}", "<font color='#1e7a4f'><b>Yes</b></font>"],
             ["Four generators held out together, 3 seeds", f"{SP['auc']:.3f}", f"{pct(SP['bal_acc'])} ± {100 * SP['std']:.1f}", "<font color='#b03a2e'><b>No</b></font>"],
             ["Held-out halves of eight non-GenVideo real sources", "", f"{pct(R2['all'])} false positives", "n/a"],
             ["A real source never seen in training (each of eight)", "", f"{pct(min(diag.values()))} to {pct(max(diag.values()))} false positives", "n/a"],
             ["GenVidBench fakes, never trained on", "", f"{ext_rng} recall", "n/a"]], [86, 18, 42, 28]),
      Spacer(1, 3 * mm),
      P(f"All use a fixed 0.5 threshold and nothing was tuned on held-out data. Balanced accuracy is the mean of fake recall and real recall, "
        f"because the held-out sets are not class-balanced. On the four-generator split Latte, 39 % of the held-out fakes, is caught only {pct(PER_GEN['Latte'])} of the "
        f"time; Veo 3, Wan 2 and Sora 2 are caught at {pct(PER_GEN['Veo3'])}, {pct(PER_GEN['Wan2'])} and {pct(PER_GEN['Sora2'])}."),
      P("What changed since 9 November", "h2"),
      *B([f"Five more real sources (eight in total). With seven others in training, an unseen Pexels drops from {pct(LSOO_v1['Pexels']['pexels'])} to {pct(diag['pexels'])}; "
          "five of the eight sources stay at 6 % or below even when left out.",
          "GenVidBench fakes as an external test; ModelScope added to training (half; the other half is external).",
          "Seed repeats and bootstrap intervals for leave-one-generator-out; leave-one-real-source-out over all eight sources.",
          "Per-domain conformal calibration (deepfake calibrate); a white-box attack; a face-swap scope check; a partial fine-tune of CLIP.",
          "A held-out, hand-labelled test of report faithfulness and two new guardrail rules.",
          "Packaging: CLI, FastAPI job API, Docker image and CI, MIT licence, v1.0.0 release of the deployed model."]),
      P("Work on the limitations after v1.0", "h2"),
      *B([f"<b>Whole video</b> (--scan): every 2 s window is scored; generated content that starts at 6 s is caught in {pct(scan['splice']['scan_2'])} of splices "
          f"(first windows only: {pct(scan['splice']['standard'])}), at {pct(scan['real']['scan_2'])} false alarms on real clips (section 5.14).",
          f"<b>Production model</b> (models/system2_full.joblib, --model): all 17 generators, 1,359 more stock clips and re-encoded copies of real footage; "
          f"{pct(prod['real']['fusion_all']['bal_acc'])} balanced accuracy on the GenVideo test split, and re-encoding raises Pexels false alarms by "
          f"{100 * (prodp['real']['pexels_as_gv']['flagged_fake'] - prodp['real']['pexels']['flagged_fake']):.0f} points instead of "
          f"{100 * (prodp['base']['pexels_as_gv']['flagged_fake'] - prodp['base']['pexels']['flagged_fake']):.0f} without those copies (section 5.15).",
          f"<b>Adversarial defence</b> (--purify): stops an attacker who ignores it, not one who adapts to it; costs "
          f"{100 * (advd['clean']['undefended']['bal_acc'] - advd['clean']['defended']['bal_acc']):.0f} points of clean accuracy (section 5.11).",
          f"<b>Reports:</b> on a third held-out sample {pct(faith4['held_out_frozen_rules']['kept_unfaithful_rate'])} of kept claims are unfaithful, after a guardrail revision (section 5.12).",
          f"<b>VLM:</b> Qwen3-VL-4B is at chance (AUC {vlm3['auc']:.2f}); the inspector stays off. <b>Default policy:</b> the scripted agent."]),
      P("Experiments after 10 November (stages 7–9, one seed each)", "h2"),
      *B([f"<b>Augmentation does not fix unseen real sources.</b> Style augmentation, style plus re-encoded real footage, and adversarial copies were each compared "
          f"with the v1.0 recipe retrained on the same data. None lowered false alarms on every unseen source, and each lowered Latte recall (baseline "
          f"{pct(aug_latte['base4'])}; {pct(aug_latte['sr'])} to {pct(aug_latte['adv'])} with them). None was adopted (section 5.16).",
          f"<b>More real data did help.</b> With the fourth real batch in training, an unseen Pexels is flagged {pct(aug_lsoo['base4']['pexels'])} instead of "
          f"{pct(aug_lsoo['final']['pexels'])}, and an unseen DAVIS {pct(aug_lsoo['base4']['davis'])} instead of {pct(aug_lsoo['final']['davis'])}.",
          f"<b>Adversarial training</b> on 400 attacked clips does not stop the white-box attack on direct input. Attacked files delivered as H.264 are now caught "
          f"({pct(adv_t['fake_eps8']['flagged_fake_file'])} at 8/255, from {pct(adv['fake_eps8']['flagged_fake_file'])}), but the attack does not optimise through the codec.",
          f"<b>Framing.</b> Very low resolution and social-media vertical framing raise false alarms on real footage (96p: {pct(frame['native']['real_new_sources']['flagged_fake'])} "
          f"to {pct(frame['lowres_96p']['real_new_sources']['flagged_fake'])}); cropping and pillarboxing do not (section 5.17).",
          f"<b>Structured report claims.</b> The LLM selects findings and code writes the sentences: 0 of {rep5['kept']} kept claims unfaithful on a fourth held-out sample (section 5.12)."]),
      P("Honest assessment", "h2"),
      P(f"Frozen CLIP features detect fully generated video well across generators, but much of what they learn is 'looks like the training reals', not "
        f"'was filmed by a camera'. Real-video diversity is what reduces this, and polished footage remains the boundary the detector is least sure about. Fusion beats every "
        f"single tool. The agentic layers work but earn little: the LLM planner matches a hand-written rule policy at about 100 times the cost, retrieval only feeds the "
        f"report, and the VLM failed validation (inverted AUC {vlm['auc']:.2f}; a larger VLM is at chance). The detector is not adversarially robust: input purification only "
        f"stops an attacker who ignores it, and adversarial training on 400 clips leaves the direct attack fully effective. Augmentation did not reduce false alarms on "
        f"unseen real sources; more real data did. With free-text claims about one kept claim in {round(1 / faith4['held_out_frozen_rules']['kept_unfaithful_rate'])} is "
        f"semantically unfaithful; with structured claims none of {rep5['kept']} was, at the price of findings that only restate tool scores."), CondPageBreak(70 * mm)]

# ---------------------------------------------------------------- 2, 3
s += [P("2. What was asked, and what was delivered", "h1"),
      table([["Request", "Delivered"],
             ["Full README", "README.md, rewritten for the final system and results"],
             ["Build the entire system", "All architecture components implemented and evaluated, except the items in section 8"],
             ["Final accuracy of at least 92 %", f"Met under leave-one-generator-out ({pct(LG['bal_acc'])}); <b>not</b> met on the four-generator split ({pct(SP['bal_acc'])})"],
             ["Install CUDA and use the GPU", "User-space CUDA 13.4 toolkit (no root); llama.cpp rebuilt with CUDA; LLM and VLM on the GPU"],
             ["Improve the system", "Multi-layer CLIP tools, second window, recompression and noise augmentation, eight real sources; DINOv2, 4 s windows, nested-CV tool selection and CLIP fine-tuning tried and not adopted"],
             ["Fix everything missing (9 November)", "Real-source diversity and leave-one-source-out; per-domain calibration; external benchmark; seeds and intervals; adversarial, face-swap and fine-tune experiments; held-out faithfulness; API, Docker, CI, licence, release"],
             ["Final report", "This document, plus docs/FINAL_REPORT.md"]], [62, 112]),
      P("3. The system", "h1"), flow(), P("Figure 1. Data flow of the system as built. The verdict always comes from the fusion box; the agent only chooses which evidence to gather.", "note"),
      P("<b>Ingestion.</b> Every clip, real or fake, is normalised identically: 16 frames at 8 fps, centre square crop, area-resize to 256 px, and a common JPEG "
        "round trip. Frame rate, resolution, aspect ratio and codec therefore cannot be used as cues. A clip is scored on its first 2 s window and, "
        "when long enough, a second window at 2 s; window scores are averaged in logit space."),
      table([["Tool", "Method", "Role"],
             ["clip_univfd", "Linear probe on mean frozen CLIP ViT-L/14 frame embeddings (UnivFD-style); per-frame scores give a suspicion timeline", "always on"],
             ["synth_video", "LightGBM on mean and spread of the 16 frame embeddings plus consecutive-frame similarity", "always on"],
             ["ml_univfd", "Linear probe on intermediate-layer CLIP CLS tokens (blocks 8, 12, 16, 20, 24)", "always on"],
             ["temporal_head", "Small transformer over the 16 CLIP frame embeddings", "optional"],
             ["ml_head", "The same transformer over the multi-layer features", "optional"],
             ["temporal", "Optical-flow, warp-residual, flicker and jerk statistics", "optional (weak)"],
             ["frequency", "Radial FFT spectrum and DCT high-frequency ratio", "optional (weak)"]], [28, 120, 26]),
      Spacer(1, 3 * mm),
      P("<b>Training data.</b> GenVideo and modern-generator training clips; ModelScope's training half; the training halves of eight real sources (Pexels, Mixkit, DAVIS, "
        "SSv2, dashcam, HMDB51, Charades, EPIC-KITCHENS); one recompression or resampling copy for half of the GenVideo training clips and a noise + H.264 copy for a "
        "further sixth. Blur is deliberately left out so that it can serve as an unseen control."),
      P("<b>Fusion.</b> Logistic regression over tool logits, one model per subset of tools so skipped tools are handled exactly, fitted on out-of-fold "
        "scores in which each group of generators is scored by tools that never saw it. No LLM can change the verdict. An optional per-domain calibration replaces the 0.5 "
        "threshold with a split-conformal one fitted on known-real clips of the deployment domain."),
      P("<b>Agent.</b> A LangGraph state machine (plan, run initial tools, assess, act, finalize) with three policies: run-all, scripted rules, and a local-LLM "
        "planner. It escalates when the probability is between 0.25 and 0.75 or the tools disagree by more than 0.5; actions come from a fixed enum chosen "
        "by Qwen3-4B with JSON-schema-constrained decoding, falling back to the scripted policy on invalid output; the budget is 12 tool calls and 180 s."),
      P("<b>Retrieval.</b> A 28-chunk hand-written forensic knowledge base, BM25 by default (dense bge-small and hybrid available), and a case memory built from "
        "training-split fakes only. <b>Report.</b> A template fills the verdict and probability; Qwen3-4B writes the claims; the guardrail removes claims with invalid "
        "citations, mismatched numbers, universal quantifiers, qualifier mismatches, values bound to the wrong tool or frame, and categorical verdict wording."),
      P("<b>Hardware.</b> Qwen3-4B and Qwen2.5-VL-3B (4-bit GGUF) on a 6 GB RTX 3060 laptop GPU, one local model in VRAM at a time. The agent takes about "
        f"{abl_llm['full_agent']['wall_s_per_video']:.1f} s per clip and a report about {rep['mean_report_seconds']:.0f} s."), CondPageBreak(70 * mm)]

# ---------------------------------------------------------------- 4 data
s += [P("4. Data and evaluation protocol", "h1"),
      table([["Source", "Clips", "Used as"],
             ["GenVideo, 10 shards of the public mirror", "12,015 (6,053 real; 10 generators)", "train / val / test"],
             ["Sora 2, Veo 3, Kling, Wan 2, HunyuanVideo", "302 / 314 / 300 / 300 / 1,517", "unseen-generator fakes"],
             ["Pexels, Mixkit stock footage", "575 / 600 real", "about half train, half held out"],
             ["HMDB51 film and web clips; SSv2 phone clips", "1,000 / 1,000 real", "about half train, half held out"],
             ["EPIC-KITCHENS, Charades, dashcam, DAVIS", "600 / 400 / 128 / 90 real", "about half train, half held out"],
             ["GenVidBench: Sora (2024), Kling, Mora", "51 / 269 / 500 fake", "external test, never trained on"],
             ["GenVidBench: ModelScope", "1,000 fake", "514 train / 486 external"],
             ["<b>Total</b>", "<b>20,961</b>", ""]], [70, 62, 42]),
      Spacer(1, 2 * mm),
      P("<b>Splits.</b> GenVideo reals are split 70 / 10 / 20; GenVideo fakes per generator except Pika and Latte, which are held out entirely; the five modern "
        "generators are held out entirely. Held-out fakes are scored against the held-out GenVideo test reals. Each new-source real clip is assigned to a training half "
        "or a held-out half ('test2', 2,196 clips) by a hash of its path; test2 is never trained on and is reported separately. DeeperForensics-1.0, FaceForensics++ "
        "and DeepSpeak need access requests; GenVidBench's real archives (49 and 80 GB) were not downloaded."),
      *B(["<b>Leave-one-generator-out (LOGO):</b> each of 16 generators is held out in turn; tools train on the other 15; fusion is calibrated on inner "
          "leave-generator-out scores; 3 seeds, per-generator bootstrap intervals.",
          "<b>System split:</b> Sora 2, Veo 3, Latte and Wan 2 held out together from tools, fusion and case memory; 3 training seeds. All later experiments use it.",
          "<b>Leave-one-real-source-out:</b> one real source removed from training entirely, for each of the eight.",
          "<b>Metrics:</b> AUC, balanced accuracy at 0.5, false-positive rate on reals, ECE, and 95 % bootstrap confidence intervals. Nothing is tuned on held-out data."]),
      P("5. Results", "h1"), P("5.1 Leave-one-generator-out (the headline protocol)", "h2"),
      table([["Tool", "AUC", "Fake recall", "Real recall", "Balanced acc", "ECE"]] +
            [[("<b>Fusion (deployed)</b>" if k == "fusion_all" else k), f"{m['auc']:.3f}", pct(m["tpr"]), pct(m["tnr"]), pct(m["bal_acc"]), f"{m['ece']:.3f}"]
             for k in ("clip_univfd", "synth_video", "temporal_head", "ml_univfd", "ml_head", "temporal", "frequency", "fusion_all") for m in [macro(v2, k)]] +
            [[f"<i>{n}</i>", f"{m['auc']:.3f}", pct(m["tpr"]), pct(m["tnr"]), pct(m["bal_acc"]), f"{m['ece']:.3f}"]
             for n, src, k in (("v1, three new sources (15 gen., 1 seed)", vd1, "fusion_all"), ("Augmentation-only, GenVideo reals (15 gen.)", va, "fusion_all"),
                               ("First system (15 gen.)", v1, "fusion")) for m in [macro(src, k)]], [58, 16, 24, 24, 30, 18]),
      Spacer(1, 2 * mm),
      P(f"Deployed: 3-seed means; seed standard deviation of the macro balanced accuracy {100 * LG_std:.1f} point. Fourteen of 16 generators reach "
        f"{pct(sorted(g['fusion_all']['bal_acc'] for g in v2.values())[2])} to {pct(max(g['fusion_all']['bal_acc'] for g in v2.values()))}; cog reaches "
        f"{pct(v2['cog']['fusion_all']['bal_acc'])}. <b>Latte is the exception at {pct(v2['Latte']['fusion_all']['bal_acc'])}</b> (95 % CI "
        f"{pct(CI['generators']['Latte']['bal_acc_ci95'][0])} to {pct(CI['generators']['Latte']['bal_acc_ci95'][1])}). Across the 48 folds the false-positive rate on the "
        f"new-source held-out reals is {pct(logo_r2['all'])} (Mixkit {pct(logo_r2['mixkit'])}, Pexels {pct(logo_r2['pexels'])}). Per-generator numbers are in Appendix A.")]
s += [Image("docs/figures/logo_per_generator.png", width=150 * mm, height=150 * mm * 5.6 / 7.5),
      P("Figure 2. Balanced accuracy per held-out generator: first system, augmentation-only model and deployed model (3 seeds, 95 % CI).", "note"), CondPageBreak(70 * mm)]

# ---------------------------------------------------------------- 5.2 - 5.7
s += [P("5.2 Four generators held out together (3 seeds)", "h2"),
      table([["System", "AUC", "Balanced acc", "New-source FPR"],
             ["synth_video alone (best AUC)", f"{sp_tool('synth_video')['auc']:.3f}", pct(sp_tool('synth_video')['bal_acc']), ""],
             ["temporal_head alone (best balanced acc)", f"{sp_tool('temporal_head')['auc']:.3f}", pct(sp_tool('temporal_head')['bal_acc']), ""],
             ["Fusion, first system", "0.986", "89.0 ± 0.1 %", ""],
             ["Fusion, augmentation-only", "0.991", "90.8 ± 0.1 %", f"{pct(r2a_all)} (3 sources, none seen)"],
             ["Fusion, v1 (three new sources)", f"{SPv1['auc']:.3f}", f"{pct(SPv1['bal_acc'])} ± {100 * SPv1['std']:.1f}", f"{pct(R2v1['all'])} (3 sources)"],
             ["<b>Fusion, deployed (eight sources)</b>", f"<b>{SP['auc']:.3f}</b>", f"<b>{pct(SP['bal_acc'])} ± {100 * SP['std']:.1f}</b>", f"<b>{pct(R2['all'])}</b> (8 sources)"]], [70, 22, 36, 46]),
      Spacer(1, 2 * mm),
      P(f"Per generator (3-seed mean), fake recall at 0.5: Veo 3 {pct(PER_GEN['Veo3'])}, Wan 2 {pct(PER_GEN['Wan2'])}, Sora 2 {pct(PER_GEN['Sora2'])}, "
        f"<b>Latte {pct(PER_GEN['Latte'])}</b>, with {pct(1 - SP['tnr'])} false alarms on GenVideo reals. At 596 clips Latte is 39 % of the held-out fakes and dominates "
        "this split. Each step that broadened the real training data lowered this number, almost entirely through Latte, and lowered false alarms on other real "
        "sources far more. Removing any one real source changes it by at most "
        f"{100 * max(abs(v - SP['bal_acc']) for v in LSOO_split.values()):.1f} points."),
      P("5.3 Real video from new sources", "h2"),
      table([["False-positive rate (test2)"] + [NAMES[k] for k in NM8] + ["All 8"],
             ["<b>Deployed, all eight seen (3 seeds)</b>"] + [f"<b>{100 * R2[k]:.1f}</b>" for k in NM8] + [f"<b>{100 * R2['all']:.1f}</b>"],
             ["This source never seen (LSOO)"] + [f"{100 * diag[k]:.1f}" for k in NM8] + [""]], [44] + [15] * 8 + [10]),
      Spacer(1, 2 * mm),
      *B([f"<b>Trained on GenVideo reals only, the detector had learned 'GenVideo-style real', not 'real'.</b> Pexels stock footage was almost all called fake "
          f"({pct(r2a['pexels'])} augmentation-only, {pct(r2n['pexels'])} without augmentation).",
          f"<b>Diversity transfers, partly.</b> With two other new sources in training an unseen Pexels was flagged at {pct(LSOO_v1['Pexels']['pexels'])}; with seven, at "
          f"{pct(diag['pexels'])}. SSv2 unseen: {pct(LSOO_v1['SSv2']['ssv2'])} then {pct(diag['ssv2'])}. Five of eight sources stay at 6 % or below even when unseen.",
          f"<b>Polished footage stays hard.</b> Stock footage and curated scenes are flagged at {pct(diag['davis'])} to {pct(diag['mixkit'])} when unseen and at "
          f"{pct(R2['davis'])} to {pct(R2['mixkit'])} after training on half of each. Clean, stabilised, colour-graded video is what modern generators imitate."]),
      P("5.4 Per-domain calibration", "h2"),
      table([["Source (unseen)", "FPR at 0.5", "FPR, k = 20 (90th pct)", "Fake recall at 0.5", "Fake recall, k = 20"]] +
            [[NAMES[k], pct(CALS[k]["fpr_default"]), f"{pct(CALS[k]['k20']['fpr_mean'])} ({pct(CALS[k]['k20']['fpr_p90'])})", pct(CALS[k]["tpr_default"]), pct(CALS[k]["k20"]["tpr_mean"])]
             for k in NM8], [38, 28, 40, 34, 34]),
      Spacer(1, 2 * mm),
      P(f"The model that never saw a source plays the detector arriving in an unfamiliar domain; k known-real clips of that source set a split-conformal threshold "
        f"(alpha = {CAL['alpha']}), {CAL['draws']} random draws per cell. The false-positive guarantee holds for every source. It is not free: where the domain looks "
        "synthetic to the detector, fake recall collapses, because the detector cannot separate the classes there; calibration makes that visible instead of hiding it in "
        "false alarms. Where the domain looks clearly real, the threshold falls and recall rises. With fewer than 19 clips the threshold is infinite."),
      P("5.5 External generalisation (GenVidBench)", "h2"),
      table([["GenVidBench subset", "Deployed, split (3 seeds)", "Deployed, LOGO mean"]] +
            [[n, pct(EXT[k]), pct(EXT_logo[k])] for n, k in (("ModelScope (other half trained on)", "ModelScope"), ("Mora (not in training)", "GVB-Mora"),
                                                             ("Sora (2024 demos)", "GVB-Sora"), ("Kling", "GVB-Kling"))], [80, 47, 47]),
      Spacer(1, 2 * mm),
      P("All four transfer; a model trained without any ModelScope clip still catches 99.6 % of them. GenVidBench's real videos were not downloaded, so false-positive "
        "rates on them are not measured."),
      P("5.6 Why Latte is missed: the resampling-history test", "h2"),
      table([["Condition (150 clips each, deployed model)", "Flagged fake", "Median p"]] +
            [[n, pct(lp[a]['flagged_fake']) + " to " + pct(lp[b]['flagged_fake']), f"{lp[a]['median_p']:.3f} to {lp[b]['median_p']:.3f}"] for n, a, b in
             (("GenVideo reals to re-encoded like Latte", "real", "real_native256"), ("Sora 2 / Veo 3 / Wan 2 to re-encoded like Latte", "fake", "fake_native256"),
              ("Latte to upscaled to 640 px, 24 fps", "latte", "latte_upscaled"), ("Held-out Pexels reals to re-encoded like GenVideo reals", "pexels", "pexels_as_gv"))], [92, 42, 40]),
      Spacer(1, 2 * mm),
      P("Latte clips are native 256×256 at 8 fps, while GenVideo reals are downscaled from 640×360. Giving reals Latte's history does not make them look fake, giving other "
        "fakes Latte's history does not hide them, and giving Latte a real-like history does not help. The resampling-history hypothesis is <b>rejected</b>: Latte is "
        "missed for what it shows. " + pexels_probe_sentence()),
      P("5.7 Shortcut checks", "h2"),
      table([["Baseline (same LOGO protocol, final data)", "AUC", "Balanced acc", "New-source FPR"],
             ["Raw container metadata only (fps, size, duration, bitrate, codec)", f"<b>{sc['meta']['logo_macro_auc']:.3f}</b>", pct(sc["meta"]["logo_macro_bal_acc"]),
              f"{pct(min(sc['meta']['new_source_fpr'].values()))} to {pct(max(sc['meta']['new_source_fpr'].values()))}"],
             ["Low-level appearance of the normalised frames", f"{sc['lowlevel']['logo_macro_auc']:.3f}", pct(sc["lowlevel"]["logo_macro_bal_acc"]),
              f"{pct(min(sc['lowlevel']['new_source_fpr'].values()))} to {pct(max(sc['lowlevel']['new_source_fpr'].values()))}"],
             ["Fusion detector (deployed)", f"{LG['auc']:.3f}", pct(LG["bal_acc"]), f"{pct(min(logo_r2[k] for k in NM8))} to {pct(max(logo_r2[k] for k in NM8))}"]], [84, 20, 28, 42]),
      Spacer(1, 2 * mm),
      P("Raw metadata ranks every fake above every real, so results on native files would measure the container; the normalised protocol is mandatory, at training and "
        "at run time. Appearance statistics of the normalised frames still reach AUC 0.77 and call many new-source reals fake: part of the separability is style or content. "
        "Audio presence is a collection shortcut that flips sign between datasets (GenVideo reals carry audio and its fakes do not; Sora 2, Veo 3 and Wan 2 fakes carry audio "
        "and the Pexels, HMDB51 and SSv2 reals do not), so audio is out of scope."),
      P("5.8 What was tried to improve the system", "h2"),
      table([["Change", "Outcome"],
             ["Second backbone (DINOv2-B)", "<b>Dropped.</b> Weaker across generators (AUC 0.92 vs 0.985), more false positives, no fusion gain"],
             ["Second analysis window (2 s)", f"Kept; small: +{100 * (abl['tools_only_2win']['bal_acc'] - abl['tools_only']['bal_acc']):.1f} point in the ablation"],
             ["Third window (4 s)", "<b>Not adopted.</b> AUC +0.004; no better balanced accuracy, false-positive rate or external recall"],
             ["Intermediate-layer CLIP features", "<b>Kept.</b> Fusion AUC 0.987 to 0.991 on the split; LOGO 96.6 to 97.3 %"],
             ["Recompression augmentation", "<b>Kept.</b> Heavy-compression fake recall 46 to 52 % to 72 to 80 %"],
             ["Noise augmentation (blur kept unseen)", "<b>Kept.</b> Noise recall 87.5 to 96–97 %; nothing else measurably changed"],
             ["Eight real sources in training", f"<b>Kept.</b> New-source false positives {pct(r2a_all)} to {pct(R2['all'])}; split 90.8 to {pct(SP['bal_acc'])}; LOGO 97.2 to {pct(LG['bal_acc'])}"],
             ["ModelScope in training", "<b>Kept.</b> Latte unchanged without it; new-source FPR 6.6 % with it vs 8.4 % without (one seed)"],
             ["Fusion tools chosen by nested CV", f"<b>Not adopted.</b> {pct(SEL['bal_acc'])} vs {pct(SP['bal_acc'])} on the split; {pct(macro(v2, 'fusion_selected')['bal_acc'])} vs {pct(LG['bal_acc'])} under LOGO"],
             ["Partial fine-tune of CLIP (last 4 blocks)", f"<b>Not adopted.</b> AUC {ft['frozen_clip_univfd']['auc']:.3f} to {ft['finetuned']['auc']:.3f}, but balanced accuracy "
              f"{pct(ft['frozen_clip_univfd']['bal_acc'])} to {pct(ft['finetuned']['bal_acc'])}, below the fusion ({pct(ft['frozen_fusion']['bal_acc'])}); lower external recall"]], [52, 122]),
      CondPageBreak(80 * mm),
      P("5.9 System ablations (full held-out split, 2,671 clips, deployed model)", "h2"),
      table([["Configuration", "AUC [95 % CI]", "Balanced acc", "Tool calls"]] +
            [[n, f"{abl[k]['auc']:.3f} [{abl[k]['auc_ci'][0]:.3f}, {abl[k]['auc_ci'][1]:.3f}]", pct(abl[k]["bal_acc"]), f"{abl[k]['mean_calls']:.1f}" + (f" ({100 * abl[k]['escalation_rate']:.0f} % escalated)" if k == "scripted_agent" else "")]
             for n, k in (("Best single tool (synth_video)", "best_single"), ("Tools only (7 tools, first window)", "tools_only"), ("Tools only, two windows", "tools_only_2win"),
                          ("+ case memory and retrieval", "+rag"), ("Scripted agent", "scripted_agent"))], [66, 52, 26, 30]),
      Spacer(1, 2 * mm),
      table([["200-clip subset", "AUC", "Balanced acc", "Tool calls", "s / video"]] +
            [[n, f"{abl_llm[k]['auc']:.3f}", pct(abl_llm[k]["bal_acc"]), f"{abl_llm[k]['mean_calls']:.1f}", f"{abl_llm[k]['wall_s_per_video']:.2f}"]
             for n, k in (("Tools only, two windows", "tools_only_2win"), ("Scripted agent", "scripted_agent"), ("<b>LLM agent (Qwen3-4B, GPU)</b>", "full_agent"))], [70, 22, 30, 26, 26]),
      Spacer(1, 2 * mm),
      *B([f"<b>RQ1, fusion vs best single tool:</b> yes. +{abl['tools_only_2win']['auc'] - abl['best_single']['auc']:.3f} AUC and "
          f"+{100 * (abl['tools_only_2win']['bal_acc'] - abl['best_single']['bal_acc']):.1f} points of balanced accuracy over synth_video on the split, with non-overlapping intervals; "
          f"+{100 * (LG['bal_acc'] - macro(v2, 'ml_head')['bal_acc']):.1f} points over the best single tool under LOGO.",
          f"<b>RQ2, LLM agent vs run-all and rules:</b> {RQ2} The LLM planner does not beat the rules.",
          "<b>RQ3, retrieval:</b> case memory and retrieval change no decision. The 200-clip subset is small and easier and is not a claim about the target."]),
      CondPageBreak(70 * mm)]

# ---------------------------------------------------------------- robustness, attack
rn = list(rob)
s += [P("5.10 Robustness to benign perturbations (RQ5)", "h2"),
      table([["Perturbation", "First system AUC / recall (n=100)", "v1 AUC / recall", "Deployed AUC", "Deployed fake recall", "Deployed real recall"]] +
            [[n.replace("_", " ") + (" *" if rob[n].get("unseen") else ""),
              (f"{rob1[n]['auc']:.3f} / {100 * rob1[n]['tpr']:.0f} %" if n in rob1 else "–"), f"{rob_v1[n]['auc']:.3f} / {100 * rob_v1[n]['tpr']:.1f} %",
              f"{rob[n]['auc']:.3f}", f"{100 * rob[n]['tpr']:.1f} %", f"{100 * rob[n]['tnr']:.1f} %"] for n in rn],
            [30, 34, 34, 22, 27, 27]),
      Spacer(1, 2 * mm),
      P(f"160 held-out fakes (40 each from Sora 2, Veo 3, Latte, Wan 2) and 160 GenVideo test reals, scored on identical perturbed clips; * = no augmentation family "
        f"covers it. AUC stays at {min(v['auc'] for v in rob.values()):.3f} or above everywhere. Heavy H.264 (CRF 35) is the hardest case at {pct(rob['h264_crf35']['tpr'])} "
        "fake recall, against 46 to 52 % before augmentation. The models are within noise of each other (one clip is 0.6 point; the 95 % interval at 85 % recall on 160 "
        "fakes is about ±5.5 points). Perturbed new-source reals were not tested.")]
s += [Image("docs/figures/robustness.png", width=165 * mm, height=165 * mm * 4.4 / 10), P("Figure 3. AUC and fake recall under perturbation; shaded perturbations are not covered by any augmentation.", "note"),
      P("5.11 Adversarial robustness (white-box PGD)", "h2"),
      table([["epsilon (of 255)", "Fakes flagged, direct", "Fakes flagged, as H.264 file", "Reals flagged, direct", "Reals flagged, as file"]] +
            [[str(e), pct(adv[f"fake_eps{e}"]["flagged_fake_input"]), pct(adv[f"fake_eps{e}"]["flagged_fake_file"]), pct(adv[f"real_eps{e}"]["flagged_fake_input"]),
              pct(adv[f"real_eps{e}"]["flagged_fake_file"])] for e in (0, 2, 4, 8)], [30, 36, 40, 34, 34]),
      Spacer(1, 2 * mm),
      P(f"The attacker knows the deployed model and perturbs the 16 normalised frames within an L-infinity ball (10 PGD steps through the four CLIP-based tools); "
        f"{adv['fake_eps0']['n']} fakes are pushed towards 'real', {adv['real_eps0']['n']} reals towards 'fake'. <b>The detector is not adversarially robust</b>: an "
        "invisible perturbation of 2/255 flips every verdict when the attacker controls the model input. H.264 delivery removes part of the weakest attack, but at 8/255 "
        f"it survives for {pct(1 - adv['fake_eps8']['flagged_fake_file'])} of fakes and frames every real clip. The attack does not optimise through the codec, so the file "
        "columns understate a determined attacker. The non-differentiable temporal and frequency tools are not fooled but are too weak to carry the fusion."),
      P("<b>Randomised purification defence</b> (--purify 4): each window is scored on four copies down-scaled by 0.5-0.8 and restored, JPEG-compressed at quality 40-70 "
        "and lightly noised, with tool logits averaged. It is tested against the attack above (naive: the attacker ignores the defence) and against an adaptive attack that "
        f"optimises through it (expectation over random purifications, straight-through JPEG gradient); {advd['fake']['n']} fakes and {advd['real']['n']} reals, direct input."),
      table([["epsilon (of 255)", "Fakes flagged: undefended", "defended, naive", "defended, adaptive", "Reals flagged: undefended", "defended, naive", "defended, adaptive"]] +
            [[e] + [pct(advd[k][c][e]) for k in ("fake", "real") for c in ("naive_undef", "naive_def", "adaptive_def")] for e in ("0", "2", "4", "8")],
            [22, 26, 24, 26, 26, 24, 26]),
      Spacer(1, 2 * mm),
      P(f"On {advd['clean']['undefended']['n']} clean clips the defence lowers balanced accuracy from {pct(advd['clean']['undefended']['bal_acc'])} to "
        f"{pct(advd['clean']['defended']['bal_acc'])} (real false alarms {pct(1 - advd['clean']['undefended']['tnr'])} to {pct(1 - advd['clean']['defended']['tnr'])}): "
        "purification is itself a re-encoding. <b>It stops an attacker who ignores it, not one who adapts to it at 4/255 or more.</b> It is opt-in; adversarial training was not attempted."),
      P("5.12 Retrieval, VLM and reports (RQ3, RQ4)", "h2"),
      *B([f"<b>Retrieval.</b> On the 24 queries written with the knowledge base every retriever saturates (recall@3 = 1.00), so the set is optimistic. On the "
          f"{RETU['distinct_queries']} distinct queries the agent actually issues for {RETU['clips']:,} clips, with relevance fixed by a rule before looking at results, "
          f"precision@3 is {RETU['bm25']['precision@3']:.2f} for BM25, {RETU['hybrid']['precision@3']:.2f} hybrid and {RETU['dense']['precision@3']:.2f} dense; BM25 is the default.",
          f"<b>VLM inspector.</b> On {vlm['n']} clips its anomaly score gives <b>AUC {vlm['auc']:.2f}</b> (95 % CI {vlm['auc_ci'][0]:.2f} to {vlm['auc_ci'][1]:.2f}), inverted: "
          f"it reported anomalies on {sum(1 for r in vlm['rows'] if r['label'] == 0 and r['score'] > 0)} of 15 real clips and "
          f"{sum(1 for r in vlm['rows'] if r['label'] == 1 and r['score'] > 0)} of 15 fakes. A larger model, Qwen3-VL-4B, on the same clips gives AUC {vlm3['auc']:.2f} "
          f"({vlm3['auc_ci'][0]:.2f} to {vlm3['auc_ci'][1]:.2f}, chance), and asked directly for the likelihood of generation it answers 0.85-0.95 for every clip (AUC "
          f"{vlm3['judge_auc']:.2f}). The inspector is kept out of the fused probability, is off by default and must not be presented as evidence.",
          f"<b>Reports.</b> Three disjoint samples of 30 clips: {rep['raw']}, {rep3['raw']} and {rep4['raw']} claims written, {rep['kept']}, {rep3['kept']} and {rep4['kept']} kept. "
          f"No claim was removed for an invalid citation, and two (third sample) for a mismatched number; removals are universal quantifiers ({rep['dropped_overgeneralisation']} / {rep3['dropped_overgeneralisation']} / {rep4['dropped_overgeneralisation']}), wrong "
          f"bindings ({rep['dropped_binding']} / {rep3['dropped_binding']} / {rep4['dropped_binding']}), qualifiers and verdict overreach. About {rep['mean_report_seconds']:.0f} s per report."]),
      table([["Hand-labelled faithfulness", "Claims", "Unfaithful", "Kept unfaithful, rules 1-4", "Kept unfaithful, rules 1-6 (deployed)", "Faithful removed"]] +
            [[n, str(f["claims"]), f"{f['unfaithful']} ({pct(f['unfaithful'] / f['claims'])})", f"{f['old']['kept_unfaithful']} of {f['old']['kept']}",
              f"<b>{f['new']['kept_unfaithful']} of {f['new']['kept']}</b> ({pct(f['new']['kept_unfaithful_rate'])}, upper bound {pct(f['new']['kept_unfaithful_rate_upper95'])})",
              str(f["new"]["dropped_faithful"])] for n, f in (("Development set (in-sample for rules 5-6)", faith), ("Second set (held-out for rules 1-6; in-sample for the revision)", faith3))] +
            [["<b>Third set (held-out for the revised rules)</b>", str(faith4["claims"]), f"{faith4['unfaithful']} ({pct(faith4['unfaithful'] / faith4['claims'])})",
              f"{faith4['old']['kept_unfaithful']} of {faith4['old']['kept']}",
              f"<b>{faith4['held_out_frozen_rules']['kept_unfaithful']} of {faith4['held_out_frozen_rules']['kept']}</b> ({pct(faith4['held_out_frozen_rules']['kept_unfaithful_rate'])})",
              str(faith4["held_out_frozen_rules"]["dropped_faithful"])]], [44, 16, 24, 28, 44, 18]),
      Spacer(1, 2 * mm),
      P("Every claim was labelled against its cited evidence by one annotator: faithful, unsupported (generalises beyond the evidence), wrong (value bound to the wrong frame "
        "or field) or overclaim (a tool score presented as a verdict). Rules 5 and 6 were written after reading the development set, so only the held-out row measures them. "
        "On the second set what slipped through bound the clip score to a frame, called 0.072 'moderate', or called a weak tool's score 'strong evidence'; the rules were revised "
        "for these and frozen before the third set was generated. The third set also exposed a tool-name bug in the binding rule (it read 'temporal head' as the temporal tool) "
        f"that removed 7 faithful claims; with it fixed, {faith4['new']['dropped_faithful']} are removed (in-sample). The guardrail checks patterns, not meaning."),
      P(f"<b>Structured claims (default since 12 November).</b> Every failure above is the LLM writing a sentence. The LLM now only selects findings, a claim kind (fusion, "
        f"tool score, listed frames, tool comparison, window change, background) and the evidence ids, and code renders each sentence from the cited values; a selection "
        f"that does not fit its kind is dropped. On a fourth held-out sample of {rep5['videos']} clips: {rep5['raw']} selections, {rep5['dropped_structure']} dropped as "
        f"malformed, <b>{rep5['kept']} kept, 0 unfaithful</b>, {rep5['mean_report_seconds']:.1f} s per report. The price is expressiveness: findings restate tool scores by design. "
        "The free-text mode is what the table above measures."),
      P("5.13 Face swaps and fine-tuning", "h2"),
      *B([f"<b>Face swaps (out of scope).</b> Five public pairs of a phone recording and the same recording with a generated face: originals "
          f"{min(r['original_p'] for r in fs['pairs']):.2f} to {max(r['original_p'] for r in fs['pairs']):.2f}, swaps {min(r['face_swapped_p'] for r in fs['pairs']):.2f} to "
          f"{max(r['face_swapped_p'] for r in fs['pairs']):.2f}; {sum(r['face_swapped_p'] >= 0.5 for r in fs['pairs'])} swap and {sum(r['original_p'] >= 0.5 for r in fs['pairs'])} "
          "original flagged. The scores do not separate the conditions: a low probability says nothing about face manipulation.",
          f"<b>Fine-tuning CLIP.</b> Training the last 4 of 24 blocks ({ft['epochs']} epochs, {ft['train_clips']:,} clips; the most a 6 GB GPU allows) raises the single CLIP "
          f"model's AUC from {ft['frozen_clip_univfd']['auc']:.3f} to {ft['finetuned']['auc']:.3f} but not its balanced accuracy ({pct(ft['finetuned']['bal_acc'])} vs "
          f"{pct(ft['frozen_clip_univfd']['bal_acc'])}), stays below the fusion and lowers GenVidBench recall (Kling {pct(ft['finetuned_ext_tpr']['GVB-Kling'])}, Sora "
          f"{pct(ft['finetuned_ext_tpr']['GVB-Sora'])}). Not adopted."]),
      P("5.14 Whole-video scan", "h2"),
      table([["Group (60 clips each)", "First windows (verdict)", "Any window >= 0.5", "Two consecutive windows >= 0.5"]] +
            [[n, pct(scan[k]["standard"]), pct(scan[k]["scan_max"]), pct(scan[k]["scan_2"])] for n, k in
             (("Held-out fakes (Sora 2, Veo 3, Wan 2)", "fake"), ("<b>6 s real, then 6 s fake</b>", "splice"), ("Real clips", "real"), ("6 s real, then 6 s of another real", "real_real"))],
            [62, 36, 36, 40]),
      Spacer(1, 2 * mm),
      P("The verdict uses the first two 2 s windows; deepfake analyze --scan also scores every 2 s window of the video and reports a timeline. The scan finds generated "
        "content that starts after the opening, usually at the window where it begins. More windows mean more chances of a false alarm, and a cut between two real clips is "
        "flagged 20 % of the time, about half of it from the re-encoding of those clips rather than the cut. The report calls a result persistent only when two consecutive windows are flagged."),
      P("5.15 Re-encoded real footage and the production model", "h2"),
      P(f"Training on recompressed copies of real footage leaves the four-generator split unchanged and halves the effect of re-encoding held-out Pexels clips (flagged "
        f"{pct(lp_s1r['pexels_as_gv']['flagged_fake'])} instead of {pct(lp['pexels_as_gv']['flagged_fake'])} when re-encoded like GenVideo), but costs recall on the never-seen "
        f"Latte ({pct(lp_s1r['latte']['flagged_fake'])} vs {pct(lp['latte']['flagged_fake'])}). For a model trained on all 17 generators plus 1,359 more stock clips:"),
      table([["Production candidate", "GenVideo test bal. acc", "New-source false positives", "Pexels: native to re-encoded", "GenVidBench Kling / Mora / Sora"]] +
            [[n, pct(prod[k]["fusion_all"]["bal_acc"]), f"{pct(prod[k]['real2_fpr']['fusion_all']['all'])} (Mixkit {pct(prod[k]['real2_fpr']['fusion_all']['mixkit'])})",
              f"{pct(prodp[k]['pexels']['flagged_fake'])} to {pct(prodp[k]['pexels_as_gv']['flagged_fake'])}",
              " / ".join(pct(prod[k]["ext_tpr"]["fusion_all"][g]) for g in ("GVB-Kling", "GVB-Mora", "GVB-Sora"))]
             for n, k in (("Without re-encoded real copies", "base"), ("<b>With them (system2_full.joblib)</b>", "real"))], [46, 26, 36, 34, 32]),
      Spacer(1, 2 * mm),
      P("More native stock footage made the model more sensitive to re-encoding; the re-encoded copies halve it at no measurable cost, so the production model uses them. "
        "It has seen every generator, so it cannot be evaluated on unseen ones; models/system2.joblib remains the evaluated v1.0 model behind every other number here."),
      CondPageBreak(70 * mm)]

# ---------------------------------------------------------------- 5.16, 5.17 (stages 7-9)
_AN = {"final": "v1.0 (earlier test set)", "base4": "<b>Matched baseline</b>", "style": "+ style", "sr": "+ style + re-encoded real", "adv": "+ adversarial"}
_rob_mean = lambda r, q: float(np.mean([v[q] for v in r.values() if isinstance(v, dict) and "auc" in v]))
s += [P("5.16 Style, re-encoding and adversarial augmentation (stages 7–9)", "h2"),
      P("Three augmentations were tested against false alarms on unseen real sources, sensitivity to re-encoding, and the white-box attack. Each changes one thing "
        "against a <b>matched baseline</b>: the v1.0 recipe retrained on the current data, which includes the fourth real batch (1,216 more Mixkit and 143 more Pexels "
        "clips, half trained on). <b>Style</b> applies colour grading, sharpening, vignette and H.264 at CRF 18–45 to a further sixth of the training rows; <b>style + "
        "re-encoded real</b> adds the re-encoded real copies of section 5.15; <b>adversarial</b> adds PGD copies of 200 fake and 200 real training clips (ε of 2, 4 or "
        "8/255, attacked against v1.0). Every run is one seed of the four-generator split. The fourth batch also enlarged the Mixkit and Pexels held-out halves, so "
        "compare the augmentations with the matched baseline only."),
      table([["Model (seed 0)", "AUC", "Balanced acc", "Latte recall", "New-source FPR: all / Pexels / Mixkit / DAVIS", "GenVidBench Kling / Sora"]] +
            [[_AN[k], f"{augs[k]['fusion_deployed']['auc']:.3f}", pct(augs[k]["fusion_deployed"]["bal_acc"]), pct(aug_latte[k]),
              " / ".join(f"{100 * augs[k]['real2_fpr']['fusion_deployed'][x]:.1f}" for x in ("all", "pexels", "mixkit", "davis")) + " %",
              " / ".join(f"{100 * augs[k]['ext_tpr']['fusion_all'][x]:.1f}" for x in ("GVB-Kling", "GVB-Sora")) + " %"] for k in AUG], [40, 14, 22, 20, 50, 28]),
      Spacer(1, 2 * mm),
      table([["FPR on a source left out of training", "Pexels", "Mixkit", "DAVIS", "SSv2"]] +
            [[("v1.0 (before the fourth batch)" if k == "final" else _AN[k])] + [f"{100 * aug_lsoo[k][x]:.1f} %" for x in ("pexels", "mixkit", "davis", "ssv2")]
             for k in ("final", "base4", "style", "sr")], [70, 26, 26, 26, 26]),
      Spacer(1, 2 * mm),
      table([["Re-encoding probe (150 clips per condition)", "Held-out Pexels: native to re-encoded like GenVideo", "Latte flagged"]] +
            [[n, f"{pct(lp_aug[k]['pexels']['flagged_fake'])} to {pct(lp_aug[k]['pexels_as_gv']['flagged_fake'])} "
                 f"(+{100 * (lp_aug[k]['pexels_as_gv']['flagged_fake'] - lp_aug[k]['pexels']['flagged_fake']):.0f})", pct(lp_aug[k]["latte"]["flagged_fake"])]
             for n, k in (("v1.0", "final"), ("+ style", "style"), ("+ style + re-encoded real", "sr"))], [60, 74, 40]),
      P("No re-encoding probe was run on the matched baseline, so this table compares with v1.0.", "note"),
      table([["ε (of 255)", "Fakes flagged, direct: v1.0 / adversarial", "Fakes flagged, file: v1.0 / adversarial", "Reals flagged, direct", "Reals flagged, file: v1.0 / adversarial"]] +
            [[str(e), f"{pct(adv[f'fake_eps{e}']['flagged_fake_input'])} / {pct(adv_t[f'fake_eps{e}']['flagged_fake_input'])}",
              f"{pct(adv[f'fake_eps{e}']['flagged_fake_file'])} / <b>{pct(adv_t[f'fake_eps{e}']['flagged_fake_file'])}</b>",
              f"{pct(adv[f'real_eps{e}']['flagged_fake_input'])} / {pct(adv_t[f'real_eps{e}']['flagged_fake_input'])}",
              f"{pct(adv[f'real_eps{e}']['flagged_fake_file'])} / <b>{pct(adv_t[f'real_eps{e}']['flagged_fake_file'])}</b>"] for e in (0, 2, 4, 8)], [18, 40, 40, 34, 42]),
      P("White-box PGD of section 5.11 on the same 40 fakes and 20 reals; the attack is recomputed against each model.", "note"),
      *B([f"<b>More real data did more than any augmentation.</b> The fourth batch, mostly Mixkit stock footage, cut an unseen Pexels from {pct(aug_lsoo['final']['pexels'])} "
          f"to {pct(aug_lsoo['base4']['pexels'])} and an unseen DAVIS from {pct(aug_lsoo['final']['davis'])} to {pct(aug_lsoo['base4']['davis'])}. An unseen Mixkit stays near 50 % under every recipe.",
          f"<b>Style augmentation</b> moved unseen-source false alarms both ways and cost {100 * (augs['base4']['fusion_deployed']['bal_acc'] - augs['style']['fusion_deployed']['bal_acc']):.1f} "
          f"points of balanced accuracy and {100 * (aug_latte['base4'] - aug_latte['style']):.1f} of Latte recall. It was not more robust to the 12 benign perturbations of "
          f"section 5.10 (same 320 clips; mean fake recall {pct(_rob_mean(rob_style['style'], 'tpr'))} against {pct(_rob_mean(rob_style['final'], 'tpr'))} for v1.0, real recall "
          f"{pct(_rob_mean(rob_style['style'], 'tnr'))} against {pct(_rob_mean(rob_style['final'], 'tnr'))}). With 20 known-real clips for calibration it keeps more recall on an "
          f"unseen Pexels ({pct(cal_style['sources']['pexels']['k20']['tpr_mean'])} against {pct(CAL['sources']['pexels']['k20']['tpr_mean'])} for v1.0), but no matched "
          "baseline was calibrated, so the gain cannot be separated from the extra data. <b>Not adopted.</b>",
          "<b>Style + re-encoded real</b> is the least sensitive to re-encoding, but its unseen-source false alarms are back at or above the baseline and it catches the "
          "fewest Latte clips. <b>Not adopted.</b>",
          f"<b>Adversarial training</b> cost {100 * (augs['base4']['fusion_deployed']['bal_acc'] - augs['adv']['fusion_deployed']['bal_acc']):.1f} points of balanced accuracy "
          f"and raised new-source false alarms. Under attack, the linear CLIP probe became robust ({pct(adv_t['fake_eps2']['flagged_by_tool_input']['clip_univfd'])} of attacked "
          f"fakes still flagged at 2/255, against {pct(adv['fake_eps2']['flagged_by_tool_input']['clip_univfd'])}), but the intermediate-layer tools and the temporal head did "
          "not, so the fused verdict still flips on every clip given direct input. Attacked frames now lose their effect after H.264 delivery, but this attack does not "
          "optimise through the codec, and no adaptive attack was run against this model. <b>Not adopted.</b>"]),
      P("None of the three changes the production model or v1.0. All results are one seed; differences of a few points are within noise."),
      P("5.17 Framing and very low resolution", "h2"),
      table([["Framing (v1.0 model)", "Fakes flagged (120)", "GenVideo reals flagged (60)", "New-source reals flagged (60)"]] +
            [[n, pct(frame[k]["fake"]["flagged_fake"]), pct(frame[k]["real_genvideo"]["flagged_fake"]), pct(frame[k]["real_new_sources"]["flagged_fake"])]
             for n, k in (("Native", "native"), ("Vertical 9:16 crop", "vertical_crop"), ("Vertical, blurred background", "vertical_blur"), ("Letterbox 2.39:1", "letterbox"),
                          ("Pillarbox 4:3", "pillarbox"), ("144p", "lowres_144p"), ("96p", "lowres_96p"))], [60, 36, 38, 40]),
      Spacer(1, 2 * mm),
      P("The same clips were re-framed with ffmpeg and scored by v1.0. Cropping to portrait and pillarboxing change nothing; letterbox bars cost fake recall. Real footage "
        "from new sources looks fake when it is very small or framed over a blurred copy of itself. With 60 reals per group one clip is 1.7 points. Low-resolution and "
        "re-framed real video should be calibrated or treated as out of scope."),
      CondPageBreak(70 * mm)]

# ---------------------------------------------------------------- engineering, not done, limits, next
s += [P("6. Engineering notes", "h1"),
      *B(["<b>GPU.</b> No root and no CUDA compiler were available. A user-space CUDA 13.4 toolkit and gcc 14 were installed with micromamba and llama.cpp was rebuilt against "
          "them. The LLM agent went from 7.8 s to about 1.6 s per clip.",
          "<b>VLM memory.</b> The image encoder's default warm-up reserved about 4.9 GB for a 1288×1288 dummy image, which does not fit next to the language model; the failed "
          "reservation then crashed on the first real image. The warm-up is skipped and the image size capped; the 256×256 keyframes are encoded as before.",
          "<b>Memory.</b> 15 GB of RAM; heavy jobs run one at a time. Feature banks are built once as memory-mapped fp16 caches keyed by the source files (bit-identical; peak "
          "3.2 GB to build), so the eight-source data fits.",
          "<b>Long jobs.</b> The evaluations ran as nine detached stage scripts that log each step's exit code; jobs started without setsid were killed when the session ended. "
          "Stage 7 stopped when the laptop shut down from overheating; the robustness script resumes and skips saved perturbations.",
          "<b>GPU sharing.</b> Stage 9 twice ran out of GPU memory because other programs held about 2.7 GB of the 6 GB. The temporal head now keeps its training rows in "
          "pinned system memory and copies each batch to the GPU; the batch order is unchanged, so the trained model is the same (a unit test checks this).",
          "<b>Network.</b> Roughly 0.2 to 1 MB/s throughout; this, not compute, dominated the schedule.",
          "<b>Credentials.</b> A Hugging Face token pasted in chat was used only as an environment variable and never written to a file; it should be revoked.",
          "<b>Bugs found and fixed.</b> A knowledge-base parser that loaded 1 chunk of 25; a resolution / frame-rate shortcut in the first model; an agent crash on undecodable "
          "files (now a clear error); a stage-script bug that logged every exit code as 0; a probe that included Pexels clips the model had trained on; a guardrail rule that "
          "read 'temporal head' as a different tool.",
          "<b>Packaging and tests.</b> pip install verified in a clean Python 3.12 environment; CLI, FastAPI job API, CPU Docker image built and smoke-tested in CI; 86 unit tests "
          "pass. The trained models and the LLM prompts are not unit tested."]),
      P("7. Limitations that bound every claim", "h1"),
      *B([f"<b>Unseen real sources.</b> A source never seen in training is flagged at up to {pct(max(diag.values()))}; polished footage stays at "
          f"{pct(R2['davis'])} to {pct(R2['mixkit'])} even when trained on. Eight sources are not coverage of real-world footage. Re-encoding real footage still raises "
          "its false alarms by about 17 points with the production model. Style and re-encoding augmentation do not fix this (section 5.16), and very low resolution or "
          "social-media framing raises false alarms on real footage to 23–47 % (section 5.17).",
          "<b>Shortcuts reduced, not removed</b> (appearance-only AUC 0.77; metadata 1.00; audio identifies the collection).",
          f"<b>Protocol dependence:</b> {pct(LG['bal_acc'])} (LOGO) versus {pct(SP['bal_acc'])} (four held out). Latte is the consistent failure.",
          "<b>Reused test sets</b> in every fold (1,159 GenVideo test reals, 2,196 new-source clips).",
          "<b>Not adversarially robust;</b> purification stops only a non-adaptive attacker, and adversarial training on 400 clips leaves the direct attack fully effective; "
          "benign perturbations are handled.",
          "<b>Agent and retrieval contributions are small or null</b>; the VLM failed with two models. About one kept free-text claim in 30 is unfaithful; structured claims (the default) had none in 92 but only restate scores.",
          "<b>Single runs and small samples</b> outside LOGO and the split (attack 60 + 30 clips, VLM 30, reports 4 × 30, scan 4 × 60, framing 120 + 120, face swaps 5 pairs); one annotator. Every stage 7–9 comparison is one seed.",
          "<b>Authored knowledge base and queries</b>; optimistic retrieval numbers.",
          "<b>Not tested:</b> face-swap datasets, audio, GenVidBench's real videos, generators released after data collection. The verdict uses the first ~4 s; "
          "--scan covers the rest at a false-alarm cost."]),
      P("8. Not implemented or not completed", "h1"),
      P("Face, audio, AV-sync and provenance tools (out of scope; audio is a collection shortcut); Grad-CAM (replaced by a per-frame timeline); cross-encoder reranker (BM25 "
        "suffices on the agent's queries); VLM features in fusion (VLM failed validation); DeeperForensics-1.0, FaceForensics++ and DeepSpeak (access requests pending), hence "
        "no face-swap measurement beyond five pairs; GenVidBench's real videos; full fine-tuning of the backbone; certified defences and adversarial training at scale (input purification and adversarial training on 400 clips were tried)."),
      P("9. Recommended next steps, in order of value", "h1"),
      *[Paragraph(t, S["bullet"], bulletText=f"{i}.") for i, t in enumerate([
          "More real-video diversity, chosen to be unlike the current eight (broadcast, drone, screen recordings, smartphone HDR, film, animation), with leave-one-source-out "
          "as the standard metric. The fourth real batch moved unseen-source false alarms more than any augmentation did (section 5.16).",
          "Ship calibration with deployments: a small sample of the target footage sets the threshold, and recall at that threshold is reported so users see when the detector cannot separate the domain.",
          "Latte-like generators: more short, low-resolution, low-motion fakes so the detector does not learn that small and static means real. Every augmentation tried lowered Latte recall.",
          "Adversarial hardening if adaptive attackers matter: input purification is not enough (section 5.11), and 400 adversarial copies made only the linear CLIP probe robust "
          "(section 5.16). Next would be many more copies, regenerated against the model being trained, measured with an attack that optimises through the codec.",
          "Framing: calibrate on, or refuse, very low-resolution and re-framed footage (section 5.17).",
          "A face-swap control on FaceForensics++ / DeeperForensics / DeepSpeak once access is granted.",
          "Replace the LLM planner with the scripted policy, or give it a decision it can influence (for example, flagging out-of-distribution footage before calibration).",
          "A semantic check for reports (a second model, or entailment against the evidence) and a second annotator."], 1)],
      P("10. Deliverables and reproduction", "h1"),
      table([["Item", "Location"],
             ["Code", "deepfake/, scripts/ (git repository, MIT licence)"],
             ["Trained system", "models/system2.joblib (evaluated v1.0; GitHub release v1.0.0, deepfake fetch-model); models/system2_full.joblib (production, all generators); earlier models for comparison"],
             ["Results and logs", "runs/*.json, runs/logs/, sample reports in runs/reports2/ to reports5/, earlier results in runs/archive_v1/"],
             ["Stage 7–9 models", "runs/stage7_models/ (style, re-encoded, adversarial, baseline and leave-one-source-out models; not committed)"],
             ["Faithfulness labels", "runs/report_faithfulness_annotations.csv (development), ..._reports3.csv and ..._reports4.csv (held-out)"],
             ["Figures", "docs/figures/"],
             ["Documents", "README.md, docs/FINAL_REPORT.md, docs/paper.md, docs/references.bib (author names TBD), this PDF"]], [40, 134]),
      Spacer(1, 3 * mm),
      P("Run heavy jobs one at a time. The full command list, including environment variables, is in README section 7. Main steps:", "body"),
      Paragraph("bash scripts/run_stage1.sh &nbsp;&nbsp;# append sources, shortcut checks, single-seed decision runs<br/>"
                "bash scripts/run_stage2.sh &nbsp;&nbsp;# deployed model (3 seeds), LOGO x 3 seeds + CIs, LSOO x 8, calibration<br/>"
                "bash scripts/run_stage3.sh &nbsp;&nbsp;# robustness, attack, ablations, reports, VLM, face swaps, Latte probe, fine-tune<br/>"
                "bash scripts/run_stage4.sh; bash scripts/run_stage5.sh; bash scripts/run_stage6.sh &nbsp;&nbsp;# limitations work: scan, defence, reports4, production model<br/>"
                "bash scripts/run_stage7.sh; bash scripts/run_stage8.sh; bash scripts/run_stage9.sh &nbsp;&nbsp;# augmentation, framing and adversarial-training experiments<br/>"
                "python scripts/eval_faithfulness.py runs/reports3 runs/report_faithfulness_annotations_reports3.csv runs/faithfulness_eval_reports3.json<br/>"
                "python scripts/make_figures.py &amp;&amp; python scripts/make_report_pdf.py", S["code"]),
      P("Analyse one video: deepfake analyze path/to/video.mp4 [--model models/system2_full.joblib] [--scan] &nbsp;(--policy llm with the local models installed)", "body"), CondPageBreak(70 * mm)]

# ---------------------------------------------------------------- appendix
gens = sorted(v2, key=lambda g: -v2[g]["fusion_all"]["bal_acc"])
s += [P("Appendix A. Per-generator leave-one-generator-out results", "h1"),
      table([["Held-out generator", "First: bal. acc", "Aug-only: bal. acc", "Deployed: AUC", "Deployed: fake recall", "Deployed: bal. acc", "Deployed: 95 % CI"]] +
            [[g, (pct(v1[g]["fusion"]["bal_acc"]) if g in v1 else "–"), (pct(va[g]["fusion_all"]["bal_acc"]) if g in va else "–"), f"{v2[g]['fusion_all']['auc']:.3f}",
              pct(v2[g]["fusion_all"]["tpr"]),
              (f"<font color='#b03a2e'><b>{pct(v2[g]['fusion_all']['bal_acc'])}</b></font>" if v2[g]["fusion_all"]["bal_acc"] < 0.92 else pct(v2[g]["fusion_all"]["bal_acc"])),
              f"{pct(CI['generators'][g]['bal_acc_ci95'][0])} to {pct(CI['generators'][g]['bal_acc_ci95'][1])}"] for g in gens],
            [30, 22, 24, 22, 26, 24, 26]),
      Spacer(1, 2 * mm),
      P("Fusion at the fixed 0.5 threshold. 'First' is the CLIP-only system; 'aug-only' adds multi-layer CLIP tools, a second window and recompression augmentation (both "
        "15 generators, one seed); 'deployed' also trains on eight real sources, ModelScope and noise copies (3-seed means with bootstrap intervals). Values below 92 % are highlighted.", "note"),
      P("Appendix B. Glossary", "h1"),
      table([["Term", "Meaning"],
             ["Balanced accuracy", "Mean of fake recall and real recall; unaffected by how many fakes versus reals the test set has"],
             ["AUC", "Probability that a random fake is scored above a random real; measures ranking, independent of the threshold"],
             ["ECE", "Expected calibration error; how far stated probabilities are from observed frequencies"],
             ["FPR", "False-positive rate: share of real clips called fake"],
             ["LOGO", "Leave-one-generator-out: train on all generators but one, test on the held-out one"],
             ["LSOO", "Leave-one-real-source-out: train without one real source, measure its false-positive rate"],
             ["test2", "The held-out halves of the eight new real sources; never trained on"],
             ["ext_test", "GenVidBench fakes used only for testing"],
             ["Conformal calibration", "A threshold set from known-real clips of a domain so that at most about 5 % of further real clips from it are flagged"],
             ["Fusion", "The calibrated classifier over tool scores that produces the verdict and probability"],
             ["Normalised pipeline", "Identical frame sampling, crop, resize and JPEG for every clip, removing format shortcuts"]], [40, 134])]

OUT.parent.mkdir(exist_ok=True)
doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=20 * mm,
                        title="Agentic Detection of Fully AI-Generated Video: Final Report", author="TBD", subject="Final project report")
doc.build(s, onFirstPage=lambda c, d: None, onLaterPages=footer)
print("wrote", OUT)
