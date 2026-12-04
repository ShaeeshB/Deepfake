"""Presentation summary PDF (landscape, one idea per page). Numbers are read from runs/ via scripts/results_final.py."""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String

FD = Path("/usr/share/fonts/noto")
for name, f in (("NS", "NotoSans-Regular"), ("NS-B", "NotoSans-Bold"), ("NS-I", "NotoSans-Italic"), ("NS-BI", "NotoSans-BoldItalic")):
    pdfmetrics.registerFont(TTFont(name, str(FD / f"{f}.ttf")))
pdfmetrics.registerFontFamily("NS", normal="NS", bold="NS-B", italic="NS-I", boldItalic="NS-BI")

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.results_final import v2, va, LG, LG_std, SP, R2, r2a, r2a_all, LSOO, LSOO_v1, NAMES, SRC8, EXT, CAL, abl, abl_llm, rep, rob, adv, faith3, faith4, vlm, vlm3, advd, scan, macro as _macro
diag = {k: LSOO[NAMES[k]][k] for k in SRC8 if k != "all"}

OUT = Path("docs/Presentation_Report.pdf")
macro = lambda k, q: _macro(v2, k)[q]
n_ge95 = sum(v2[g]["fusion_all"]["bal_acc"] >= 0.95 for g in v2)

NAVY, BLUE, LIGHT, GREY, GREEN = colors.HexColor("#1b2a41"), colors.HexColor("#2f5f9e"), colors.HexColor("#eef3f9"), colors.HexColor("#5b6573"), colors.HexColor("#1e7a4f")
W, H = landscape(A4); CW = W - 36 * mm
st = dict(
    title=ParagraphStyle("t", fontName="NS-B", fontSize=34, leading=40, textColor=NAVY, spaceAfter=10),
    sub=ParagraphStyle("s", fontName="NS", fontSize=15, leading=21, textColor=GREY, spaceAfter=14),
    h=ParagraphStyle("h", fontName="NS-B", fontSize=23, leading=28, textColor=NAVY, spaceAfter=3),
    kick=ParagraphStyle("k", fontName="NS", fontSize=12.5, leading=17, textColor=BLUE, spaceAfter=10),
    body=ParagraphStyle("b", fontName="NS", fontSize=12.5, leading=18, spaceAfter=7),
    bul=ParagraphStyle("bu", fontName="NS", fontSize=12.5, leading=18, leftIndent=16, bulletIndent=2, spaceAfter=6),
    cell=ParagraphStyle("c", fontName="NS", fontSize=10.5, leading=14), cellb=ParagraphStyle("cb", fontName="NS-B", fontSize=10.5, leading=14),
    head=ParagraphStyle("hd", fontName="NS-B", fontSize=10.5, leading=14, textColor=colors.white),
    big=ParagraphStyle("big", fontName="NS-B", fontSize=34, leading=38, textColor=BLUE, alignment=TA_CENTER),
    cap=ParagraphStyle("cap", fontName="NS", fontSize=10.5, leading=14, textColor=GREY, alignment=TA_CENTER),
    note=ParagraphStyle("n", fontName="NS-I", fontSize=9.5, leading=13, textColor=GREY),
)
P = lambda t, s="body": Paragraph(t, st[s])
BL = lambda items: [Paragraph(t, st["bul"], bulletText="•") for t in items]
pct = lambda x: f"{100 * x:.1f}%"


def cards(items, widths=None):
    n = len(items); w = (CW - (n - 1) * 5 * mm) / n
    cells = [[[Paragraph(v, st["big"]), Paragraph(c, st["cap"])] for v, c in items]]
    t = Table(cells, colWidths=[w] * n, hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("BOX", (0, 0), (-1, -1), 0, colors.white), ("INNERGRID", (0, 0), (-1, -1), 5 * mm, colors.white),
                           ("TOPPADDING", (0, 0), (-1, -1), 12), ("BOTTOMPADDING", (0, 0), (-1, -1), 12), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return t


def table(rows, widths):
    data = [[Paragraph(str(c), st["head"] if i == 0 else st["cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * mm for w in widths])
    s = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#d5dbe3")),
         ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5), ("LEFTPADDING", (0, 0), (-1, -1), 7)]
    s += [("BACKGROUND", (0, i), (-1, i), LIGHT) for i in range(2, len(rows), 2)]
    t.setStyle(TableStyle(s)); return t


def flow():
    d = Drawing(CW, 74 * mm)
    def box(x, y, w, h, text, fill=LIGHT, bold=False):
        d.add(Rect(x, y, w, h, rx=4, ry=4, fillColor=fill, strokeColor=BLUE, strokeWidth=1))
        lines = text.split("\n")
        for k, ln in enumerate(lines):
            d.add(String(x + w / 2, y + h / 2 + (len(lines) - 1) * 5.5 - k * 11 - 3.5, ln, textAnchor="middle", fontName="NS-B" if (bold and k == 0) else "NS", fontSize=10, fillColor=NAVY))
    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=GREY, strokeWidth=1.1)); d.add(Polygon([x2, y2, x2 - 4, y2 + 3, x2 - 4, y2 - 3] if x2 > x1 else [x2, y2, x2 + 3, y2 + 4, x2 - 3, y2 + 4], fillColor=GREY, strokeColor=GREY))
    bh = 16 * mm
    box(0, 56 * mm, 36 * mm, bh, "Video"); arrow(36 * mm, 64 * mm, 46 * mm, 64 * mm)
    box(46 * mm, 56 * mm, 70 * mm, bh, "Ingestion\nnormalised frames", bold=True); arrow(116 * mm, 64 * mm, 126 * mm, 64 * mm)
    box(126 * mm, 56 * mm, CW - 126 * mm, bh, "Agent (LangGraph)\nlocal-LLM planner", fill=colors.HexColor("#dce8f7"), bold=True)
    xs = [0, 66 * mm, 132 * mm, 198 * mm]; labels = ["Forensic tools\n7 detectors", "VLM inspector\nkeyframe notes", "Knowledge base\nretrieval (RAG)", "Case memory\nknown fakes"]
    wbox = 60 * mm
    for x, l in zip(xs, labels):
        box(x, 28 * mm, wbox, bh, l); arrow(CW - 40 * mm, 56 * mm, x + wbox / 2, 44 * mm)
    box(46 * mm, 0, 90 * mm, bh, "Fusion = the verdict\ncalibrated probability", fill=colors.HexColor("#dce8f7"), bold=True)
    box(150 * mm, 0, CW - 150 * mm, bh, "Cited report\nlocal LLM + guardrail"); arrow(136 * mm, 8 * mm, 150 * mm, 8 * mm)
    arrow(30 * mm, 28 * mm, 70 * mm, 16 * mm); arrow(CW - 30 * mm, 28 * mm, 110 * mm, 16 * mm)
    return d


def footer(c, doc):
    c.saveState(); c.setFont("NS", 8.5); c.setFillColor(GREY)
    c.drawString(18 * mm, 8 * mm, "Agentic detection of fully AI-generated video"); c.drawRightString(W - 18 * mm, 8 * mm, f"{doc.page}")
    c.setFillColor(BLUE); c.rect(0, H - 4 * mm, W, 4 * mm, stroke=0, fill=1); c.restoreState()


s = []
# 1 ---------------------------------------------------------------- title
s += [Spacer(1, 26 * mm), P("Agentic Detection of Fully AI-Generated Video", "title"),
      P("Forensic detectors, a calibrated verdict and a local-LLM agent that explains its findings, all running on one laptop GPU", "sub"), Spacer(1, 8 * mm),
      cards([(pct(macro("fusion_all", "bal_acc")), "balanced accuracy, tested on generators the system never saw"),
             (f"{macro('fusion_all', 'auc'):.3f}", "AUC across 16 held-out generators, 3 seeds"),
             ("6 GB", "of GPU memory: fully local, no cloud API")]), Spacer(1, 12 * mm),
      P("Sora 2 &nbsp;·&nbsp; Veo 3 &nbsp;·&nbsp; Kling &nbsp;·&nbsp; Wan 2 &nbsp;·&nbsp; HunyuanVideo &nbsp;·&nbsp; ModelScope &nbsp;·&nbsp; and ten open-source generators &nbsp;|&nbsp; v1.0, MIT licence", "note"), PageBreak()]

# 2 ---------------------------------------------------------------- approach
s += [P("The approach", "h"), P("Detection comes from forensic models. The language models plan and explain; they never decide.", "kick"),
      table([["Principle", "How it is built"],
             ["<b>The verdict is a calibrated probability</b>", "A fusion classifier combines the tool scores. No prompt can change the answer, and it is reproducible."],
             ["<b>An agent decides what evidence to gather</b>", "A local LLM chooses which extra checks to run when the first results are uncertain, within a fixed budget."],
             ["<b>Every claim in the report is cited</b>", "Each statement must point to a tool output; a six-rule guardrail removes uncited claims, wrong numbers, over-generalisations, misbound values and verdict wording."],
             ["<b>Fair by construction</b>", "All videos pass through one normalised pipeline, so frame rate, resolution and codec cannot give the answer away."],
             ["<b>Fully local</b>", "Qwen3-4B and Qwen2.5-VL-3B run on the GPU next to the detectors. Nothing leaves the machine."]], [78, 190]), PageBreak()]

# 3 ---------------------------------------------------------------- architecture
s += [P("The system", "h"), P("Seven forensic tools, retrieval, an agent and a cited report, with the fusion model as the single source of the verdict.", "kick"), flow(), Spacer(1, 4 * mm),
      table([["Tool", "What it looks at"],
             ["CLIP frame probe, CLIP statistics model", "Frozen CLIP ViT-L/14 features of sampled frames: a linear probe and a gradient-boosted model"],
             ["Multi-layer CLIP probe and head", "Intermediate-layer CLIP features that keep low-level generation traces"],
             ["Temporal transformer, optical-flow, frequency", "Frame-sequence consistency, motion statistics and spectral fingerprints"]], [90, 178]), PageBreak()]

# 4 ---------------------------------------------------------------- headline
s += [P("Results: detection on unseen generators", "h"),
      P("Each of the 16 generators was held out in turn: trained on the other 15, tested on the one it had never seen (3 seeds).", "kick"),
      cards([(pct(macro("fusion_all", "bal_acc")), "balanced accuracy (macro average)"), (f"{macro('fusion_all', 'auc'):.3f}", "AUC"),
             (f"{n_ge95} of 16", "generators at 95% or above"), (f"{macro('fusion_all', 'ece'):.3f}", "calibration error (ECE)")]), Spacer(1, 6 * mm),
      Image("docs/figures/logo_per_generator.png", width=124 * mm, height=124 * mm * 5.6 / 7.5, hAlign="CENTER"), PageBreak()]

# 5 ---------------------------------------------------------------- real footage
s += [P("Results: real footage from other sources", "h"),
      P("The most important test: does the detector leave ordinary real video alone?", "kick"),
      cards([(pct(r2a["pexels"]), "of Pexels stock clips called fake when trained on GenVideo reals only"),
             (pct(R2["all"]), "false positives on eight new real sources after training on half of each"),
             (pct(diag["pexels"]), "on Pexels when it is left out, with seven other sources in training (was " + pct(LSOO_v1["Pexels"]["pexels"]) + ")")]), Spacer(1, 4 * mm),
      Image("docs/figures/g14_real_sources.png", width=150 * mm, height=150 * mm * 3.8 / 7.2, hAlign="CENTER"),
      P("Real-video diversity transfers in part: five of eight sources stay at 6% or below even when never seen. Polished stock and curated footage stays hard.", "note"), PageBreak()]

# 5b --------------------------------------------------------------- calibration, external, attack
s += [P("Results: new domains, other benchmarks, attackers", "h"),
      P("Three checks beyond the training distribution.", "kick"),
      cards([("≈5%", "false positives in any new domain after calibrating on 20 known-real clips"),
             (f"{100 * min(EXT.values()):.0f}–{100 * max(EXT.values()):.1f}%", "of GenVidBench fakes caught, never trained on"),
             ("2/255", "pixel change that flips every verdict in a white-box attack")]), Spacer(1, 6 * mm),
      *BL([f"<b>Calibration has a price.</b> Where a domain looks synthetic to the detector, recall falls with the threshold (Pexels {pct(CAL['sources']['pexels']['tpr_default'])} to "
           f"{pct(CAL['sources']['pexels']['k20']['tpr_mean'])}): it exposes where the detector cannot separate real from fake instead of hiding it in false alarms.",
           "<b>External fakes transfer.</b> Mora and ModelScope are caught even when no clip of them was in training; Kling and the 2024 Sora are the hardest.",
           f"<b>Not adversarially robust.</b> Delivered as an H.264 file, an 8/255 attack still hides {pct(1 - adv['fake_eps8']['flagged_fake_file'])} of fakes; input purification "
           f"stops only an attacker who ignores it (adaptive attack at 4/255: {pct(advd['fake']['adaptive_def']['4'])} of fakes caught). "
           f"Benign degradations are fine: AUC {min(v['auc'] for v in rob.values()):.3f} or above under 12 perturbations."]), PageBreak()]

# 6 ---------------------------------------------------------------- components
rows = [["Component", "Result"]]
rows += [["Fusion vs the best single tool", f"AUC {abl['tools_only_2win']['auc']:.3f} vs {abl['best_single']['auc']:.3f}; balanced accuracy {pct(abl['tools_only_2win']['bal_acc'])} vs {pct(abl['best_single']['bal_acc'])} (non-overlapping 95% intervals)"],
         ["Agent efficiency", f"Within {100 * (abl['tools_only_2win']['bal_acc'] - abl['scripted_agent']['bal_acc']):.1f} point of running every tool, with {abl['scripted_agent']['mean_calls']:.1f} tool calls per video instead of {abl['tools_only_2win']['mean_calls']:.1f}"],
         ["LLM planner vs fixed rules", f"Same accuracy ({pct(abl_llm['full_agent']['bal_acc'])} vs {pct(abl_llm['scripted_agent']['bal_acc'])}); the LLM takes {abl_llm['full_agent']['wall_s_per_video']:.1f} s per video"],
         ["Reports", f"Every citation valid and nearly every quoted number matched; on the latest held-out reports {faith4['held_out_frozen_rules']['kept_unfaithful']} of {faith4['held_out_frozen_rules']['kept']} kept claims are still wrong in meaning (hand-labelled)"],
         ["Robustness", f"AUC {min(v['auc'] for v in rob.values()):.3f} or above under 12 perturbations, 5 of them never seen in training; fake recall {pct(rob['h264_crf35']['tpr'])} even at H.264 CRF 35"],
         ["Retrieval and VLM", f"BM25 is 99% precise on the agent's real queries but changes no decision; the VLM inspector failed with two models (AUC {vlm['auc']:.2f} inverted, {vlm3['auc']:.2f})"]]
s += [P("Results: what each layer adds", "h"), P("Every layer is measured against a simpler alternative.", "kick"), table(rows, [70, 198]), Spacer(1, 6 * mm),
      cards([(f"+{100 * (abl['tools_only_2win']['bal_acc'] - abl['best_single']['bal_acc']):.1f} pts", "balanced accuracy from fusion"),
             (f"{abl['tools_only_2win']['mean_calls'] / abl['scripted_agent']['mean_calls']:.1f}×", "fewer tool calls with the agent"), ("68", "automated tests passing")]), PageBreak()]

# 7 ---------------------------------------------------------------- engineering + stress test
s += [P("Built to be run and reproduced", "h"), P("A complete research system, not a notebook.", "kick"),
      *BL(["<b>One command:</b> <font name='NS-B'>deepfake analyze video.mp4</font> returns the verdict, the probability, the suspicious frames and a cited report.",
           "<b>HTTP API, Docker image and Gradio demo;</b> per-domain calibration with <font name='NS-B'>deepfake calibrate</font>; the model is a v1.0.0 release.",
           "<b>GPU-accelerated local LLMs:</b> CUDA 13.4 installed in user space and llama.cpp rebuilt against it; the agent went from 7.8 s to about 1.6 s per video.",
           "<b>Reproducible:</b> fixed seeds, deterministic generator-disjoint splits, every number generated from saved result files, and scripts for each experiment.",
           "<b>Tested:</b> 68 automated tests covering normalisation, metrics, the guardrail, the agent, calibration, the API and the data splits; CI builds the Docker image."]),
      Spacer(1, 4 * mm),
      table([["Evaluation", "AUC", "Result"],
             ["Leave-one-generator-out, 16 generators, 3 seeds (headline)", f"{LG['auc']:.3f}", pct(LG["bal_acc"]) + f" ± {100 * LG_std:.1f} balanced accuracy"],
             ["Stress test: Sora 2, Veo 3, Latte and Wan 2 all removed from training at once (3 seeds)", f"{SP['auc']:.3f}", pct(SP["bal_acc"]) + " balanced accuracy"],
             ["Real clips from eight non-GenVideo sources (held-out halves)", "", pct(R2["all"]) + " false positives"]], [160, 30, 78]),
      P("All held-out data is scored at a fixed 0.5 threshold with no tuning on test data. The 92% target is met on the first protocol and not on the stress test, mainly because of one generator (Latte).", "note"), PageBreak()]

# 8 ---------------------------------------------------------------- takeaways
s += [P("Takeaways", "h"), P("", "kick"),
      *BL([f"A fully local, agentic detector reaches <b>{pct(LG['bal_acc'])} balanced accuracy on generators it has never seen</b>, and catches most fakes from an independent benchmark.",
           "The verdict is a <b>calibrated probability</b>; the LLM only plans checks and writes a <b>cited, guardrailed</b> explanation.",
           "Fusing complementary tools beats the best single detector, and the agent comes close to the full pipeline with <b>less than half the tool calls</b>.",
           f"<b>Real footage from unfamiliar sources is the weak point:</b> up to {pct(max(diag.values()))} false positives on a source never trained on. Diversity and per-domain calibration help; this must be reported, not hidden.",
           "The LLM planner, retrieval and the VLM add little accuracy; the detector is <b>not robust to a white-box attacker</b>, even with input purification.",
           f"<b>Whole-video scan</b> finds generated content that starts later ({pct(scan['splice']['scan_2'])} of splices), and a <b>production model</b> trained on all generators halves the effect of re-encoding real footage.",
           "Runs end to end on a <b>single 6 GB laptop GPU</b>, with a command-line tool, a demo and a reproducible evaluation."]),
      Spacer(1, 6 * mm), P("Next steps", "kick"),
      *BL(["Many more, deliberately different real-video sources, with leave-one-source-out false-positive rates as a standard metric.",
           "Ship per-domain calibration with every deployment, and report recall at the calibrated threshold.",
           "Targeted data for low-resolution generators such as Latte; adversarial training at scale if adaptive attackers matter (400 copies were not enough)."]), Spacer(1, 6 * mm),
      P("Full technical details, tables and limitations: <b>Final_Report.pdf</b> &nbsp;|&nbsp; code and instructions: <b>README.md</b>", "note")]

doc = SimpleDocTemplate(str(OUT), pagesize=landscape(A4), leftMargin=18 * mm, rightMargin=18 * mm, topMargin=14 * mm, bottomMargin=16 * mm,
                        title="Agentic Detection of Fully AI-Generated Video: Presentation Report", author="TBD")
doc.build(s, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
