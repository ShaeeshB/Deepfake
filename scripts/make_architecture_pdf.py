"""docs/Architecture_Explained.pdf: a stage-by-stage explanation of the complete system, with diagrams.
Parameters quoted here were checked against the code and the deployed model (models/system2.joblib)."""
import json
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import CondPageBreak, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.results_final import LG, SP, R2, r2a_all, abl, abl_llm, rep, faith3, faith4, vlm, vlm3, rob, RETU, sc, rep5

FD = Path("/usr/share/fonts/noto")
for n, f in (("NS", "NotoSans-Regular"), ("NS-B", "NotoSans-Bold"), ("NS-I", "NotoSans-Italic"), ("NS-BI", "NotoSans-BoldItalic"), ("NM", "NotoSansMono-Regular")):
    pdfmetrics.registerFont(TTFont(n, str(FD / f"{f}.ttf")))
pdfmetrics.registerFontFamily("NS", normal="NS", bold="NS-B", italic="NS-I", boldItalic="NS-BI")

NAVY, BLUE, LIGHT, GREY, GREEN, AMBER, RED = (colors.HexColor(c) for c in ("#1b2a41", "#2f5f9e", "#eef3f9", "#5b6573", "#1e7a4f", "#b9770e", "#b03a2e"))
MID = colors.HexColor("#dce8f7"); WARM = colors.HexColor("#fdf1e0"); MINT = colors.HexColor("#e3f3ea")
CW = 174 * mm
st = dict(
    title=ParagraphStyle("t", fontName="NS-B", fontSize=26, leading=31, textColor=NAVY, spaceAfter=8), sub=ParagraphStyle("s", fontName="NS", fontSize=12.5, leading=17, textColor=GREY, spaceAfter=12),
    h1=ParagraphStyle("h1", fontName="NS-B", fontSize=15, leading=19, textColor=NAVY, spaceBefore=12, spaceAfter=6, keepWithNext=1),
    h2=ParagraphStyle("h2", fontName="NS-B", fontSize=11, leading=14, textColor=BLUE, spaceBefore=8, spaceAfter=3, keepWithNext=1),
    body=ParagraphStyle("b", fontName="NS", fontSize=9.4, leading=13.3, spaceAfter=5), note=ParagraphStyle("n", fontName="NS-I", fontSize=8.2, leading=11, textColor=GREY, spaceAfter=6),
    cell=ParagraphStyle("c", fontName="NS", fontSize=8.2, leading=10.6), head=ParagraphStyle("hd", fontName="NS-B", fontSize=8.2, leading=10.6, textColor=colors.white),
    bul=ParagraphStyle("bu", fontName="NS", fontSize=9.2, leading=12.8, leftIndent=13, bulletIndent=2, spaceAfter=3),
    code=ParagraphStyle("co", fontName="NM", fontSize=7.5, leading=9.8, textColor=NAVY, backColor=LIGHT, borderPadding=4, spaceAfter=7, leftIndent=3))
P = lambda t, s="body": Paragraph(t, st[s]); BL = lambda xs: [Paragraph(t, st["bul"], bulletText="•") for t in xs]


def table(rows, widths):
    data = [[Paragraph(str(c), st["head"] if i == 0 else st["cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1)
    s = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), .25, colors.HexColor("#d5dbe3")), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 5)]
    s += [("BACKGROUND", (0, i), (-1, i), LIGHT) for i in range(2, len(rows), 2)]
    t.setStyle(TableStyle(s)); return t


def callout(text, color=BLUE):
    t = Table([[Paragraph(text, st["body"])]], colWidths=[CW])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("LINEBEFORE", (0, 0), (0, -1), 3, color), ("LEFTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)])); return t


# ---------------------------------------------------------------- diagram helpers
def new(h_mm): return Drawing(CW, h_mm * mm)
def box(d, x, y, w, h, text, fill=LIGHT, bold=True, size=7.6, stroke=BLUE):
    d.add(Rect(x * mm, y * mm, w * mm, h * mm, rx=3, ry=3, fillColor=fill, strokeColor=stroke, strokeWidth=.9))
    lines = text.split("\n")
    for k, ln in enumerate(lines):
        d.add(String((x + w / 2) * mm, (y + h / 2) * mm + (len(lines) - 1) * (size + 1.6) / 2 - k * (size + 1.6) - size * .35, ln, textAnchor="middle", fontName="NS-B" if (bold and k == 0) else "NS", fontSize=size, fillColor=NAVY))
def arrow(d, x1, y1, x2, y2, label=None, color=GREY):
    X1, Y1, X2, Y2 = x1 * mm, y1 * mm, x2 * mm, y2 * mm; d.add(Line(X1, Y1, X2, Y2, strokeColor=color, strokeWidth=1))
    import math
    a = math.atan2(Y2 - Y1, X2 - X1); L = 3.2; W = 1.9
    d.add(Polygon([X2, Y2, X2 - L * math.cos(a) + W * math.sin(a), Y2 - L * math.sin(a) - W * math.cos(a), X2 - L * math.cos(a) - W * math.sin(a), Y2 - L * math.sin(a) + W * math.cos(a)], fillColor=color, strokeColor=color))
    if label: d.add(String((X1 + X2) / 2, (Y1 + Y2) / 2 + 2, label, textAnchor="middle", fontName="NS-I", fontSize=6.4, fillColor=GREY))
def cap(text): return P(text, "note")


# ---------------------------------------------------------------- diagrams
def d_overview():
    d = new(112)
    box(d, 0, 98, 24, 12, "Video"); arrow(d, 24, 104, 32, 104)
    box(d, 32, 98, 52, 12, "1  Ingestion\nnormalised frames, 2 windows", MID); arrow(d, 84, 104, 92, 104)
    box(d, 92, 98, 82, 12, "4  Agent (LangGraph state machine)\nplans, escalates, stops: never decides", WARM);
    for x, t, f in ((0, "2  Forensic tools\n7 detectors, scores + evidence", LIGHT), (45, "6  VLM inspector\nkeyframe notes (experimental)", LIGHT), (90, "5a  Knowledge base\nBM25 + dense retrieval", LIGHT), (135, "5b  Case memory\n6,257 known fakes", LIGHT)):
        box(d, x, 66, 39, 14, t, f, size=7.2); arrow(d, 133, 98, x + 19.5, 80)
    box(d, 12, 36, 74, 14, "3  Fusion: calibrated logistic regression\nTHE VERDICT = a probability", MINT); box(d, 96, 36, 78, 14, "7  Report: Qwen3-4B writes claims\ntemplate fills the verdict; guardrail checks", MID)
    arrow(d, 19.5, 66, 40, 50); arrow(d, 154.5, 66, 70, 50); arrow(d, 86, 43, 96, 43, "probability"); arrow(d, 64, 66, 135, 50); arrow(d, 109, 66, 135, 50)
    box(d, 12, 10, 74, 14, "Output: verdict, probability,\nsuspicious frames", LIGHT, size=7.2); box(d, 96, 10, 78, 14, "Output: report.json + report.md\n(every claim cites evidence ids)", LIGHT, size=7.2)
    arrow(d, 49, 36, 49, 24); arrow(d, 135, 36, 135, 24)
    d.add(String(0, 3, "Green = the only component that sets the probability. Amber = chooses evidence. Blue = informs or explains.", fontName="NS-I", fontSize=6.8, fillColor=GREY)); return d


def d_ingest():
    d = new(66)
    xs = [(0, "Video file\nany codec, size, fps"), (36, "Sample\n16 frames at 8 fps\nwindow start 0 s (and 2 s)"), (72, "Centre\nsquare crop"), (101, "Area resize\nto 256 × 256"), (136, "Common JPEG\nround trip, q = 80")]
    for i, (x, t) in enumerate(xs):
        w = [32, 32, 25, 31, 38][i]; box(d, x, 40, w, 20, t, LIGHT if i else MID, size=7.0)
        if i: arrow(d, xs[i - 1][0] + [32, 32, 25, 31, 38][i - 1], 50, x, 50)
    box(d, 40, 22, 94, 11, "Tensor (16, 256, 256, 3): identical for every clip", MINT, size=7.6); arrow(d, 155, 40, 134, 30)
    for x, t in ((0, "CLIP ViT-L/14\nfinal embedding\n16 × 768"), (47, "CLIP mid layers\nCLS of blocks 8,12,16,20,24\n16 × 5120"), (94, "Optical-flow stats\n10 numbers"), (136, "Spectrum stats\n49 numbers")):
        box(d, x, 0, 38 if x < 136 else 38, 15, t, LIGHT, size=6.6, bold=False); arrow(d, 87, 22, x + 19, 15)
    return d


def d_fusion():
    d = new(76)
    box(d, 0, 62, 80, 12, "Training pool: generators 1…14 (+ train reals)", MID, size=7.2)
    for i, x in enumerate((0, 20, 40, 60)):
        box(d, x, 46, 18, 10, f"group {i + 1}", LIGHT, size=7.0, bold=False)
    arrow(d, 40, 62, 40, 56)
    box(d, 90, 56, 84, 18, "For each group k:\ntrain every tool on the other 3 groups,\nscore group k (never seen by that tool)", WARM, size=7.0)
    arrow(d, 80, 52, 90, 62); box(d, 90, 34, 84, 14, "Out-of-fold scores for every training video\n(each one scored by tools that never saw its generator)", LIGHT, size=7.0); arrow(d, 132, 56, 132, 48)
    box(d, 90, 12, 84, 16, "Fit logistic regression on logit(tool scores)\none model per subset of tools (16) × with / without\ncase-memory feature = 32 models", MINT, size=6.9); arrow(d, 132, 34, 132, 28)
    box(d, 0, 12, 80, 16, "At inference: run the chosen tools,\naverage their windows in logit space,\npick the model for exactly that subset", LIGHT, size=6.9); arrow(d, 90, 20, 80, 20)
    box(d, 0, 0, 80, 7, "calibrated probability, threshold 0.5", MID, size=6.8); arrow(d, 40, 12, 40, 7); return d


def d_agent():
    d = new(80)
    box(d, 0, 58, 28, 16, "plan\nopen windows,\ncase memory", LIGHT, size=6.8); box(d, 36, 58, 30, 16, "run_initial\nthe 3 base tools", LIGHT, size=6.8); box(d, 74, 58, 36, 16, "assess\nfuse to get p,\ncheck uncertainty", MID, size=6.8)
    arrow(d, 28, 66, 36, 66); arrow(d, 66, 66, 74, 66)
    box(d, 74, 28, 36, 18, "act\nchoose ONE action\n(LLM or rules)", WARM, size=6.8)
    arrow(d, 84, 58, 84, 46); arrow(d, 100, 46, 100, 58, color=AMBER)
    d.add(String(82 * mm, 52 * mm, "uncertain,", textAnchor="end", fontName="NS-I", fontSize=6.4, fillColor=GREY)); d.add(String(82 * mm, 48.5 * mm, "budget left", textAnchor="end", fontName="NS-I", fontSize=6.4, fillColor=GREY))
    d.add(String(102 * mm, 50 * mm, "next state", fontName="NS-I", fontSize=6.4, fillColor=GREY))
    box(d, 130, 58, 44, 16, "finalize\nknowledge-base query,\nfinal fusion", MINT, size=6.8); arrow(d, 110, 66, 130, 66)
    d.add(String(120 * mm, 69 * mm, "confident, or", textAnchor="middle", fontName="NS-I", fontSize=6.4, fillColor=GREY)); d.add(String(120 * mm, 62 * mm, "budget spent", textAnchor="middle", fontName="NS-I", fontSize=6.4, fillColor=GREY))
    box(d, 122, 26, 52, 22, "Actions (fixed list)\nrun_tool:<tool>\nsecond_window, query_kb\nvlm_inspect, finish", LIGHT, size=6.5); arrow(d, 110, 37, 122, 37)
    box(d, 0, 2, 174, 16, "Uncertain = fused p between 0.25 and 0.75, or tool scores differ by more than 0.5.\nBudget = 12 tool calls and 180 s. LLM output is JSON-schema constrained; invalid twice: use the rules.", LIGHT, size=6.9, bold=False); return d


def d_rag():
    d = new(66)
    box(d, 0, 52, 40, 12, "Finding as text\n'high scores from X; p about  0.5'", WARM, size=6.6); arrow(d, 40, 58, 52, 62); arrow(d, 40, 58, 52, 50)
    box(d, 52, 56, 58, 10, "Dense: bge-small in Qdrant (optional)", LIGHT, size=6.8, bold=False); box(d, 52, 44, 58, 10, "Keyword: BM25 over 28 chunks (default)", LIGHT, size=6.8, bold=False)
    arrow(d, 110, 61, 122, 56); arrow(d, 110, 49, 122, 53); box(d, 122, 46, 52, 16, "Top 3 chunks (BM25);\nhybrid mode merges both\nby reciprocal-rank fusion", MINT, size=6.8)
    box(d, 0, 18, 40, 14, "Mean CLIP embedding\nof the clip", LIGHT, size=6.6); arrow(d, 40, 25, 52, 25)
    box(d, 52, 14, 58, 22, "Case memory (Qdrant / matrix)\n6,771 mean embeddings of\ntraining-split fakes", LIGHT, size=6.8); arrow(d, 110, 25, 122, 25)
    box(d, 122, 14, 52, 22, "max cosine similarity,\nan optional fusion feature\n(weight 0.81 on that scale)", MINT, size=6.8); return d


def d_report():
    d = new(70)
    box(d, 0, 52, 42, 14, "Evidence table\nfusion#1, tool ids, KB ids", LIGHT, size=6.8); arrow(d, 42, 59, 54, 59)
    box(d, 54, 52, 48, 14, "Qwen3-4B (JSON schema)\n3 to 5 claims + evidence ids", WARM, size=6.8); arrow(d, 102, 59, 114, 59)
    box(d, 114, 38, 60, 28, "Guardrail, per claim (6 rules):\n1 ids exist  2 decimals match\n3 no 'all frames'  4 high/low agrees\n5 value bound to its own tool/frame\n6 no verdict words ('confirms')", MID, size=6.6)
    arrow(d, 144, 38, 144, 28, "pass"); arrow(d, 114, 46, 100, 30, "fail: dropped and counted", color=RED)
    box(d, 100, 14, 74, 14, "report.json  +  report.md", MINT, size=7.2)
    box(d, 0, 14, 80, 14, "Verdict + probability: a TEMPLATE filled\nfrom the fusion output (LLM cannot touch)", MINT, size=6.6); arrow(d, 80, 21, 100, 21)
    d.add(String(0, 3, "Dropped claims are logged, so the rate of unsupported claims before the guardrail is measurable.", fontName="NS-I", fontSize=6.8, fillColor=GREY)); return d


def d_train():
    d = new(62)
    items = [(0, "data/manifest/\nsynthetic.csv\n20,961 clips"), (36, "Feature extraction\nCLIP · mid layers ·\nflow · spectrum (cached)"), (74, "Train + calibrate\nsystem2.py:\nout-of-fold fusion"), (112, "Deploy\nmodels/system2.joblib\ntools + 32 fusions + memory"), (146, "Evaluate\nablations, robustness,\nreports, figures")]
    ws = [32, 34, 34, 30, 28]
    for (x, t), w in zip(items, ws): box(d, x, 36, w, 20, t, MID if x in (74, 112) else LIGHT, size=6.5)
    for i in range(4): arrow(d, items[i][0] + ws[i], 46, items[i + 1][0], 46)
    box(d, 0, 6, 82, 22, f"Protocol A: leave-one-generator-out\n15 folds, each generator unseen: {100 * LG['bal_acc']:.1f} %", LIGHT, size=6.8); box(d, 92, 6, 82, 22, f"Protocol B: four generators removed together\n3 seeds: {100 * SP['bal_acc']:.1f} %", LIGHT, size=6.8)
    arrow(d, 90, 36, 40, 28); arrow(d, 90, 36, 130, 28); return d


# ---------------------------------------------------------------- content
ex = json.load(open("runs/reports2/02.json")); trace = ex["trace"]
trace_txt = "<br/>".join(f"{i + 1}. {t[:118] + ('…' if len(t) > 118 else '')}" for i, t in enumerate(trace))

s = [P("Agentic AI-Generated-Video Detector", "title"), P("The complete architecture, explained stage by stage", "sub"),
     P("This document explains how the system works from a video going in to a cited report coming out: what each component does, what it receives and returns, why it exists, and how it is trained and "
       "deployed. It describes the system as built; the numbers quoted come from the saved evaluation results, and the parameters were checked against the code and the deployed model.", "body"),
     callout("<b>The one-sentence version.</b> Forensic models score a video, a calibrated fusion model turns the scores into the verdict, a local-LLM agent decides which checks to run when things are unclear, "
             "retrieval supplies forensic context, and a second LLM writes a report whose every claim must cite a tool output."),
     P("How to read this document", "h2"),
     table([["Section", "Answers"], ["1  The big picture", "What the parts are and who is allowed to decide what"], ["2  Ingestion", "How a video becomes a fixed, fair input"], ["3  Forensic tools", "What produces the evidence"],
            ["4  Fusion", "How scores become a calibrated probability"], ["5  The agent", "How evidence gathering is controlled"], ["6  Retrieval and case memory", "Where forensic context comes from"],
            ["7  VLM inspector", "The keyframe-inspection component and its status"], ["8  Report and guardrail", "How explanations are written and checked"], ["9  Runtime", "Models, GPU memory, timings, interfaces, code map"],
            ["10  Training and evaluation", "How the system is built and tested"], ["11  Design decisions", "Why it is built this way, and what each part measurably contributes"]], [48, 126]), PageBreak()]

s += [P("1. The big picture", "h1"), d_overview(), cap("Figure 1. The complete architecture. Numbers refer to the sections of this document."),
      P("Design principles", "h2"),
      table([["Principle", "What it means in the system"],
             ["The verdict is not an LLM's opinion", "Only the fusion model (3) produces the probability. The LLMs cannot change it, so it is reproducible and cannot be talked into a different answer."],
             ["The agent controls evidence, not outcomes", "It decides which tools to run, whether to look at a second time window and when to stop. It never sees or sets the final score. It is compared against rules and run-everything baselines."],
             ["Every claim must be traceable", "Evidence has ids (<font name='NM'>synth_video#2</font>, <font name='NM'>fusion#1</font>, knowledge-base chunk ids). A claim without valid ids and matching numbers is removed."],
             ["Every video is treated identically", "One normalised pipeline removes frame rate, resolution, aspect ratio and codec, which would otherwise give the answer away."],
             ["Everything runs locally", "Detectors, a 4B agent/report LLM and a 3B vision model fit on one 6 GB GPU. No cloud calls, nothing leaves the machine."]], [52, 122]),
      P("Who decides what", "h2"),
      table([["Question", "Decided by", "Why not the LLM"], ["Is the video fully AI-generated, and with what probability?", "Fusion model (3)", "LLMs are unreliable at judging pixels and are not calibrated"],
             ["Which checks to run next?", "Agent: rules or LLM planner (5)", "This is exactly what an LLM can usefully plan"], ["What do the findings mean?", "Knowledge base (6) and report LLM (8)", "Needs language, but is checked against evidence"],
             ["Is a sentence in the report allowed?", "Guardrail (8)", "A deterministic check, not another model"]], [64, 50, 60]), PageBreak()]

s += [P("2. Ingestion: from any video to a fixed input", "h1"), d_ingest(), cap("Figure 2. Every clip, real or generated, goes through exactly the same steps."),
      P("Raw files differ wildly: real clips in the data are mostly 640×360 at 24 fps and about 10 s long, while generated clips range from 256×256 at 8 fps to 1440×1440 and from 2 s to 15 s. A classifier given the raw files "
        "can reach AUC 1.000 from container metadata alone, which says nothing about generation artifacts. Normalisation removes those cues:"),
      table([["Step", "Detail", "Removes"], ["Sample 16 frames at 8 fps", "Fixed timestamps from the window start (0 s; a second window starts at 2 s)", "Frame rate and duration differences"],
             ["Centre square crop", "Largest centred square", "Aspect ratio, letterbox bars"], ["Area resize to 256 px", "Anti-aliased downscale or upscale", "Native resolution"],
             ["Common JPEG round trip", "Quality 80 applied to every frame", "Codec and compression-history differences"]], [48, 70, 56]),
      P("Short clips repeat their last frame and report how many real frames they had; a second window is used only if the clip has at least 12 frames there. From the tensor, four feature sets are computed once and cached:", "body"),
      table([["Feature set", "Computation", "Size"], ["CLIP final embedding", "OpenAI CLIP ViT-L/14, frozen, fp16; each frame resized to 224 and L2-normalised", "16 × 768"],
             ["CLIP mid-layer features", "CLS token of transformer blocks 8, 12, 16, 20 and 24, each L2-normalised (kept in the same forward pass)", "16 × 5,120"],
             ["Optical-flow statistics", "Farnebäck flow between consecutive frames at 128 px: mean and spread of motion, warp residual, flicker, jerk", "10 numbers"],
             ["Spectrum statistics", "Radial average of the 2-D Fourier power spectrum (48 bins) plus the DCT high-frequency ratio", "49 numbers"]], [40, 108, 26]), PageBreak()]

s += [P("3. Forensic tools: where the evidence comes from", "h1"),
      P("Every tool is a small trained model on top of the cached features. Each returns the same <font name='NM'>ToolResult</font> record, which is what reports are allowed to cite."),
      table([["Field", "Meaning"], ["id", "Unique within a run, e.g. <font name='NM'>ml_univfd#3</font>; the handle used for citation"], ["tool, version", "Which detector and which trained checkpoint"],
             ["score", "P(synthetic) from this tool alone, uncalibrated"], ["confidence", "How far the score is from 0.5, in [0, 1]"], ["evidence", "Value statements and, for the CLIP probe, the three most suspicious frames with timestamps"],
             ["params, runtime_s", "Which window and frames were used; how long it took"]], [34, 140]),
      P("The seven tools", "h2"),
      table([["Tool", "Input", "Model", "Cost", "Role"],
             ["clip_univfd", "mean of 16 CLIP embeddings", "Logistic regression (UnivFD-style probe)", "1", "base; also gives per-frame scores"],
             ["synth_video", "mean, spread and frame-to-frame similarity of the embeddings (1,539 values)", "LightGBM, 400 trees, 15 leaves", "1", "base"],
             ["ml_univfd", "mean of the mid-layer features", "Logistic regression", "1", "base"],
             ["temporal_head", "the 16-frame CLIP sequence", "1-layer transformer (width 128, 4 heads) + pooled linear output", "1", "optional"],
             ["ml_head", "the 16-frame mid-layer sequence", "same transformer", "1", "optional"],
             ["temporal", "10 flow statistics", "Logistic regression", "3", "optional"],
             ["frequency", "49 spectrum values", "Logistic regression", "1", "optional"]], [26, 46, 52, 12, 38]),
      P("<b>Training.</b> All tools use class-balanced weights (real and generated count equally). The CLIP final-layer tools are trained on every valid analysis window of a training clip; the multi-layer and hand-crafted tools use the first window only. "
        "The transformer heads use frame dropout (10 %), AdamW with a one-cycle schedule and 20 epochs. <b>Windows:</b> a video's score from a tool is the mean logit over its valid windows, but only the CLIP-based tools (clip_univfd, synth_video, temporal_head) are scored on the second window; the rest use the first.", "body"),
      P("<b>Cost</b> is a relative unit the agent reports: the flow tool is the only expensive one (3), because it needs optical flow on the frames; the others are single model calls.", "note"), PageBreak()]

s += [P("4. Fusion: from tool scores to the verdict", "h1"), d_fusion(), cap("Figure 3. The fusion is fitted only on scores produced by tools that had never seen the video's generator."),
      P("Why out-of-fold scores matter. Tools score the videos they were trained on far too confidently. If the fusion were fitted on those scores, it would learn to trust the tools too much, and the 0.5 threshold would be wrong for new "
        "generators. Instead, training generators are split into 4 groups; each group is scored by tools trained on the other three, and the fusion is fitted on those honest scores. Its 0.5 threshold therefore reflects how the tools behave on generators they have not seen."),
      P("What the fusion computes", "h2"),
      table([["Detail", "Value"], ["Model", "Logistic regression with class-balanced sample weights; input = logit of each tool's score (window-averaged), optionally plus the case-memory similarity"],
             ["Missing tools", "One model per subset of optional tools (16) and per case-memory choice (2) = 32 models, so a tool the agent skipped is simply absent; no imputation"],
             ["Decision", "Accuracy is measured with a fixed 0.5 threshold. In the report, wording is: probability at least 0.65 'likely fully AI-generated'; at most 0.35 'no strong evidence' (not proof of authenticity); between 'inconclusive'. The probability itself is always shown"]], [34, 140]),
      P("Learned weights (full model, coefficient on the logit of each tool's score; the scales differ per tool, so treat them as indicative)", "h2"),
      table([["ml_univfd", "synth_video", "temporal (flow)", "frequency", "clip_univfd", "ml_head", "temporal_head", "case-memory sim."], ["0.47", "0.46", "0.53", "0.06", "0.04", "0.04", "−0.03", "0.81"]], [20, 22, 24, 20, 22, 18, 26, 22]),
      P("The verdict leans on the multi-layer probe, the statistics model and the flow tool; the temporal transformer head carries almost no weight. This is why, in the example in section 5, a high temporal-head score did not move the verdict.", "note"), PageBreak()]

s += [P("5. The agent: controlling evidence gathering", "h1"), d_agent(), cap("Figure 4. The agent is a LangGraph state machine; assess and act repeat until the result is confident or the budget is spent."),
      P("Three policies share the same graph, tools and fusion, so they can be compared fairly:"),
      table([["Policy", "Behaviour"], ["run_all", "Runs every tool on the first window (optionally also the second window) and stops. No decisions."],
             ["scripted", "Runs the 3 base tools. If uncertain, escalates in a fixed order: temporal_head, second window, flow tool, frequency, then any other optional tool. Stops when confident or out of budget."],
             ["llm", "Same trigger, but the local Qwen3-4B chooses the next action from the remaining options, with JSON-schema-constrained output and a one-line reason. Two invalid outputs: it falls back to the scripted rules."]], [24, 150]),
      P("Escalation and limits", "h2"),
      *BL(["<b>Uncertain</b> means the fused probability is between 0.25 and 0.75, or the highest and lowest tool scores differ by more than 0.5.",
           "<b>Actions</b> come from a fixed list (<font name='NM'>run_tool:&lt;tool&gt;</font>, <font name='NM'>second_window</font>, <font name='NM'>query_kb</font>, <font name='NM'>vlm_inspect</font>, <font name='NM'>finish</font>); an invalid or unavailable choice is never executed.",
           "<b>Budget:</b> at most 12 tool calls and 180 s per video. <b>Case memory</b> is cheap and is computed once at the start when enabled.",
           "<b>The fusion is recomputed after every action</b>, so the agent only ever sees a calibrated probability, never raw scores alone."]),
      KeepTogether([P("A real trace (clip: Sora 2, uncertain after the base tools)", "h2"), P(trace_txt.replace("&", "&amp;"), "code"),
      P("In this case the agent used the whole budget (11 calls) and the verdict stayed low (p = 0.044), so the clip was missed. The free-text reasons are logged for inspection only; they do not affect the score and can be inconsistent "
        "or contain stray non-English fragments from the small model.", "note")]), CondPageBreak(100 * mm)]

s += [P("6. Retrieval and case memory", "h1"), d_rag(), cap("Figure 5. Two retrieval components: a forensic knowledge base for explanations, and a case memory of known fakes for the fusion."),
      P("Knowledge base", "h2"),
      P("Twenty-eight hand-written chunks cover generator families, artifact types, the meaning and limits of each tool, failure modes and policy. A query is the agent's findings written as text (for example, 'high synthetic scores from "
        f"clip_univfd; fused probability near one half'). It is answered by BM25 keyword scoring by default; dense embeddings (bge-small-en-v1.5 in an embedded Qdrant collection) and a hybrid of both (reciprocal-rank fusion) are available. On the queries the agent actually issues, BM25 is the most precise ({RETU['bm25']['precision@3']:.2f} precision@3 against {RETU['hybrid']['precision@3']:.2f} hybrid and {RETU['dense']['precision@3']:.2f} dense). "
        "The top three chunks become citable evidence in the report. The agent can also request a query as an action; otherwise one is made automatically at the end."),
      P("Case memory", "h2"),
      P("The mean CLIP embedding of every synthetic video in the training pool (6,771 vectors) is stored. For a new video, the maximum cosine similarity to any stored fake is computed and can be given to the fusion as an extra feature "
        "(a near-duplicate of a known fake scores high). The memory contains only training-split videos, never held-out generators or test data, to avoid leakage, and the fusion can run with or without it."),
      P("What is stored, and what is retrieved", "h2"),
      table([["", "Content", "Size", "Used for"], ["Knowledge base", "Forensic text chunks with ids", "28 chunks", "Context for the agent and citations in the report"],
             ["Case memory", "Mean CLIP embeddings of training fakes", "6,771 × 768", "Optional fusion feature"]], [30, 62, 28, 54]),
      P("7. VLM inspector (experimental)", "h1"),
      P("A local vision-language model (Qwen3-VL-4B when present, otherwise Qwen2.5-VL-3B; 4-bit; DEEPFAKE_VLM selects) looks at four keyframes (frames 0, 5, 10 and 15 of the window) and returns schema-constrained observations: a category "
        "(anatomy, text, lighting and shadows, physics and motion, texture and background, or none found), the frame, a short description and a confidence. It is designed as an <b>evidence-only</b> component: its output can be cited in a "
        "report but is never an input to the fusion, and the agent can invoke it as an action. In evaluation it did not separate real from generated clips (AUC " + f"{vlm['auc']:.2f}" + ", inverted, with Qwen2.5-VL; " + f"{vlm3['auc']:.2f}" + " with Qwen3-VL), so it is off by default and its notes should not be treated as reliable evidence. "
        "On a 6 GB GPU the image encoder's default warm-up does not fit next to the language model, so the warm-up is skipped and the image size capped (keyframes are 256×256).", "body"), PageBreak()]

s += [P("8. Report generation and the guardrail", "h1"), d_report(), cap("Figure 6. The verdict is written by a template; the LLM only writes claims, and each claim is checked before it appears."),
      table([["Check", "Rule", "Failing claim"], ["1  Valid citation", "Every evidence id the claim cites must exist in this run (tool results, <font name='NM'>fusion#1</font>, retrieved chunk ids)", "Dropped: 'invalid citation'"],
             ["2  Numbers match", "Every decimal or percentage in the claim must equal a number in the cited evidence (tolerance 0.006)", "Dropped: 'number mismatch'"],
             ["3  No over-generalisation", "No universal wording such as 'all frames' or 'every frame', since the evidence lists only a few frames", "Dropped: 'overgeneralisation'"],
             ["4  Qualifier agrees", "A claim that says 'high' must cite values of at least 0.6 somewhere; 'low' must cite a value of at most 0.4", "Dropped: 'qualifier mismatch'"],
             ["5  Binding", "A value must be attributed to the tool, frame or field it belongs to in the cited evidence (no clip score presented as a frame value, no invented frames; a value written before 'at frame N' must be frame N's; 'temporal head' is a different tool from 'temporal')", "Dropped: 'binding mismatch'"],
             ["6  No verdict overreach", "No categorical verdict wording such as 'confirms', 'proves', 'clearly' or 'strong evidence' for a single tool score", "Dropped: 'verdict overreach'"]], [38, 100, 36]),
      P(f"The rate of claims removed is recorded, so how often the LLM writes unsupported claims is measurable (deployed model, {rep['videos']} videos: {rep['raw']} claims, {rep['dropped_invalid_citation']} invalid citations, {rep['dropped_number']} number mismatches, {rep['dropped_overgeneralisation']} removed for over-generalisation, {rep['dropped_binding']} for binding, {rep['dropped_overreach']} for overreach). "
        f"Hand labelling of held-out samples shows what the rules miss: 6 of 91 kept claims were still unfaithful before the last revision, and "
        f"{faith4['held_out_frozen_rules']['kept_unfaithful']} of {faith4['held_out_frozen_rules']['kept']} on a new sample after it. "
        f"<b>Structured claims (the default since 12 November).</b> The LLM no longer writes sentences: it selects a claim kind (fusion, tool score, listed frames, tool comparison, "
        f"window change, background) and the evidence ids, and code renders the sentence from the cited values; a selection that does not fit its kind is dropped. On a fresh "
        f"sample of 30 clips none of {rep5['kept']} kept claims was unfaithful. The free-text mode with the six rules above remains available. "
        "Outputs are <font name='NM'>report.json</font> (verdict, probability, suspicious time ranges, kept and dropped claims, all evidence, the agent trace) and a readable <font name='NM'>report.md</font>.", "body"),
      P("Example of a rendered report (excerpt, from an earlier run)", "h2"),
      P("<b>Verdict:</b> likely fully AI-generated<br/><b>Calibrated probability:</b> 0.999<br/><i>The verdict and probability come from the calibrated fusion model, not from the language model.</i><br/>"
        "• The fusion probability of full AI generation is 0.999. [fusion#1]<br/>• The ml_univfd detector assigns a synthetic probability of 0.999 with 100% confidence. [ml_univfd#3]<br/>"
        "<b>Most suspicious frames:</b> 0.62–0.75 s: frame 5 P(synthetic)=0.977 [clip_univfd#1]", "code"),
      P("The checks test form, not meaning: a claim can pass while restating scores without insight, and the reports are mostly literal restatements of the evidence.", "note")]

s += [CondPageBreak(60 * mm), P("9. Runtime and deployment", "h1"),
      table([["Component", "Model", "Where", "Notes"], ["Frame features", "CLIP ViT-L/14 (OpenAI), fp16", "GPU (about 1 GB)", "One forward pass gives both the final and the mid-layer features"],
             ["Tool heads", "Logistic regression, LightGBM, small transformers", "CPU / GPU", "Tiny; scoring a clip takes milliseconds"], ["Agent and report LLM", "Qwen3-4B-Instruct-2507, Q4_K_M", "GPU via llama.cpp (CUDA)", "Greedy decoding (temperature 0, fixed seed), JSON-schema constrained"],
             ["VLM", "Qwen2.5-VL-3B Q4_K_M + vision projector", "GPU via llama.cpp", "Loaded only when requested; the LLM is unloaded first"], ["Retrieval", "bge-small-en-v1.5, BM25, embedded Qdrant", "CPU", "Index built in memory at start-up"]], [30, 52, 34, 58]),
      P("<b>GPU memory.</b> Only one local LLM sits in VRAM at a time: loading the vision model first unloads the text model, and vice versa, so everything fits in 6 GB. The CLIP model stays loaded alongside.", "body"),
      P("<b>Measured timings</b> (RTX 3060 laptop GPU): the LLM agent about " + f"{abl_llm['full_agent']['wall_s_per_video']:.1f}" + " s per video on cached features (" + f"{abl_llm['scripted_agent']['wall_s_per_video']:.2f}" + " s for the rule-based agent); a written report about " + f"{rep['mean_report_seconds']:.0f}" + " s; a complete command-line run on a new clip about 26 s, including loading all models; "
        "loading the 4B model takes about 3 s.", "body"),
      P("Interfaces", "h2"),
      *BL(["<b>CLI:</b> <font name='NM'>deepfake analyze video.mp4</font> writes <font name='NM'>report.json</font> and <font name='NM'>report.md</font>; <font name='NM'>--policy scripted|run_all|llm</font> (scripted by default), "
           "<font name='NM'>--model</font> (e.g. the production model <font name='NM'>models/system2_full.joblib</font>), <font name='NM'>--scan</font> (every 2 s window), <font name='NM'>--purify K</font>, <font name='NM'>--vlm</font>, <font name='NM'>--calibration NAME</font>.",
           "<b>Per-domain calibration:</b> <font name='NM'>deepfake calibrate clips/*.mp4 --name studio</font> fits a split-conformal threshold from at least 19 known-real clips of a domain; reports then show the domain-adjusted probability.",
           "<b>HTTP API:</b> <font name='NM'>deepfake serve</font> starts a FastAPI job queue (POST /v1/jobs, GET /v1/jobs/{id}, GET /v1/health); a CPU Docker image wraps it.",
           "<b>Gradio demo:</b> <font name='NM'>deepfake demo</font>: upload a video, pick a policy, see the verdict, the report and the agent's steps. <b>Model:</b> <font name='NM'>deepfake fetch-model</font> downloads the v1.0.0 release."]),
      P("Code map", "h2"),
      table([["Path", "Role"], ["deepfake/ingest/normalize.py", "Section 2: the shortcut-controlled frame extraction"], ["deepfake/tools/", "Section 3: features (clip.py, handcrafted.py), models (system2.py, temporal_head.py), inference (suite2.py), ToolResult (base.py)"],
             ["deepfake/agent/", "Section 5: graph.py (state machine), policy.py (LLM action choice), llm.py (local model loading)"], ["deepfake/rag/", "Section 6: kb.py (retrieval), case_memory.py"],
             ["deepfake/vlm/inspector.py", "Section 7"], ["deepfake/report/generator.py", "Section 8: report writing and guardrail"], ["deepfake/eval/", "Metrics and the retrieval evaluation"], ["deepfake/cli.py, api.py, calibrate.py, ui/", "Interfaces and per-domain calibration"],
             ["scripts/", "Feature extraction, training and evaluation scripts"], ["docs/kb/chunks.md", "The 28-chunk knowledge base"], ["models/system2.joblib", "Deployed tools, 32 fusion models and the case memory"]], [58, 116]), CondPageBreak(90 * mm)]

s += [P("10. Training and evaluation architecture", "h1"), d_train(), cap("Figure 7. From the data manifest to the reported numbers."),
      table([["Stage", "What happens"], ["Manifest", "20,961 clips with origin, generator and split: GenVideo, five modern generators, GenVidBench fakes (external test; ModelScope half in training), and 4,393 real clips from eight new sources split into train / test2 halves; held-out generators, test2 and ext_test are never in training"],
             ["Feature extraction", "The three extractors cache CLIP embeddings, multi-layer features and flow/spectrum statistics per clip and window, so training and evaluation never re-decode video"],
             ["Training", "Tools are trained on the pool plus deterministic augmented copies (recompression / resampling for half of GenVideo training clips, noise + H.264 for a further sixth); the fusion is fitted on out-of-fold scores (section 4); the system, 32 fusion models and the case memory are exported to one file"],
             ["Protocol A", "Leave-one-generator-out: each of 16 generators is held out in turn (3 seeds), so every result is on a generator the tools never saw"],
             ["Protocol B", "Four generators (Sora 2, Veo 3, Latte, Wan 2) are removed together, with 3 training seeds, a harder test with less modern training signal"],
             ["Protocol C", "Leave-one-real-source-out: each of eight real sources is removed from training in turn, to measure false positives on a real source never seen; the same models test per-domain calibration"],
             ["Evaluation", "Ablations (best single tool, all tools, extra window, case memory, scripted and LLM agents), robustness to 12 perturbations including 5 unseen, a white-box attack, false-positive rates on held-out new-source reals, GenVidBench fakes, a re-encoding probe, shortcut baselines, hand-labelled report faithfulness and retrieval checks"]], [34, 140]),
      P("Nothing is tuned on held-out data: the decision threshold is fixed at 0.5, tools and fusion never see the held-out generators or the test-split real clips, and the case memory is built from the training pool only.", "body"),
      P("11. Design decisions and what each part measurably contributes", "h1"),
      table([["Component", "Why it is there", "Measured contribution"],
             ["Normalised ingestion", "Raw metadata classifies perfectly; need results that reflect the pixels", f"Essential: metadata-only AUC {sc['meta']['logo_macro_auc']:.3f} on raw files; appearance-only AUC {sc['lowlevel']['logo_macro_auc']:.2f} after normalisation"],
             ["Frozen CLIP + light heads", "Generalises across generators better than training a network from scratch; fits a 6 GB GPU", "Carries the result: AUC 0.97 to 0.99 alone on held-out generators"],
             ["Mid-layer CLIP features", "Final-layer features smooth away low-level traces", "Fusion AUC 0.987 to 0.991 on the stress test; LOGO balanced accuracy 96.6 to 97.3 %"],
             ["Recompression + noise augmentation", "Fixed-threshold recall collapsed under heavy compression", f"Recall at H.264 CRF 35: 46 % to {100 * rob['h264_crf35']['tpr']:.0f} %; AUC {min(v['auc'] for v in rob.values()):.3f} or above under all 12 perturbations; no protection against a white-box attack"],
             ["Eight real sources in training", "GenVideo-only training called 95 % of Pexels clips fake", f"New-source false positives {100 * r2a_all:.1f} % to {100 * R2['all']:.1f} %; transfers partly to a source left out (Pexels unseen 53 %)"],
             ["Calibrated fusion", "One reproducible probability that the LLMs cannot change", f"Beats the best single tool by {100 * (abl['tools_only_2win']['bal_acc'] - abl['best_single']['bal_acc']):.1f} points of balanced accuracy (non-overlapping intervals)"],
             ["Agent", "Spend tool calls only when the first result is unclear", f"Within {100 * (abl['tools_only_2win']['bal_acc'] - abl['scripted_agent']['bal_acc']):.1f} point of running everything with {abl['scripted_agent']['mean_calls']:.1f} instead of {abl['tools_only_2win']['mean_calls']:.1f} calls"],
             ["LLM planner (vs rules)", "Let a model choose the next check", "No accuracy gain over the scripted rules; about 100× slower"],
             ["Knowledge base, case memory", "Ground explanations; match known fakes", "No decision changed; BM25 supplies precise, citable context for reports"],
             ["VLM inspector", "Semantic cues (hands, text, shadows)", f"Did not validate (AUC {vlm['auc']:.2f} inverted; {vlm3['auc']:.2f} with Qwen3-VL); evidence-only and off by default"],
             ["Report guardrail", "Keep explanations tied to evidence", f"0 invalid citations; on the latest held-out reports {100 * faith4['held_out_frozen_rules']['kept_unfaithful_rate']:.1f} % of kept claims still unfaithful (6.6 % before the last revision, 11.1 % with the first four rules)"]], [38, 62, 74]),
      P("Glossary", "h2"),
      table([["Term", "Meaning"], ["Out-of-fold score", "A score produced by a model that was not trained on that example's generator"], ["Logit", "log(p / (1 − p)); the scale on which scores are averaged and fused"],
             ["Balanced accuracy", "Mean of fake recall and real recall"], ["AUC", "Chance that a random fake scores above a random real; ignores the threshold"], ["Leave-one-generator-out", "Train on all generators but one; test on the one left out"],
             ["Window", "A 2 s span of 16 frames at 8 fps from which features are computed"]], [38, 136])]

doc = SimpleDocTemplate("docs/Architecture_Explained.pdf", pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=20 * mm,
                        title="Agentic AI-generated-video detector: the complete architecture explained", author="TBD")
def foot(c, d):
    c.saveState(); c.setFont("NS", 7.5); c.setFillColor(GREY); c.drawString(18 * mm, 10 * mm, "Architecture explained: agentic detection of fully AI-generated video"); c.drawRightString(192 * mm, 10 * mm, f"Page {d.page}")
    c.setStrokeColor(colors.HexColor("#d5dbe3")); c.line(18 * mm, 14 * mm, 192 * mm, 14 * mm); c.restoreState()
doc.build(s, onFirstPage=lambda c, d: None, onLaterPages=foot); print("wrote docs/Architecture_Explained.pdf")
