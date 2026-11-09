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
    xs = [0, 44 * mm, 88 * mm, 132 * mm]; labels = ["Forensic tools\n7 tools, scores + evidence", "VLM inspector\nevidence only (failed)", "Knowledge base\nBM25 + dense (RAG)", "Case memory\nknown synthetic videos"]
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


s = []
# ---------------------------------------------------------------- title
s += [Spacer(1, 28 * mm), P("Agentic Detection of Fully AI-Generated Video", "title"),
      P("Final project report: forensic tools, calibrated fusion, retrieval and a local-LLM agent, evaluated under generator and real-source shift", "sub"),
      P("9 November 2026 (supersedes 1 November) &nbsp;|&nbsp; Local models only, one 6 GB GPU &nbsp;|&nbsp; Authors: TBD", "note"), Spacer(1, 8 * mm),
      callout(f"<b>Headline (deployed model).</b> Leave-one-generator-out balanced accuracy <b>{pct(LG['bal_acc'])}</b> (AUC {LG['auc']:.3f}) over 15 generators, "
              f"each held out from training: the 92 % target is <b>met</b>. Holding out four generators together (Sora 2, Veo 3, Latte, Wan 2) it is "
              f"<b>{pct(SP['bal_acc'])}</b> (AUC {SP['auc']:.3f}): the target is <b>not met</b>, mainly because of one generator, Latte."),
      Spacer(1, 4 * mm),
      callout(f"<b>The main open problem is real video from new sources.</b> Trained on GenVideo reals only, the detector called "
              f"<b>{pct(r2a['pexels'])}</b> of held-out Pexels stock clips and {pct(r2a['ssv2'])} of Something-Something v2 phone clips fake. Training on half of "
              f"three new real sources brings the held-out false-positive rate to <b>{pct(R2['all'])}</b> (Pexels {pct(R2['pexels'])}), but a real source left out of "
              f"training stays almost as bad as before.", RED),
      Spacer(1, 4 * mm),
      callout("<b>What this document is.</b> A complete account of what was built, how it was tested, what the numbers do and do not show, "
              "what failed, and what remains. Tables are generated from the saved result files in <font name='NM'>runs/</font>.", GREEN),
      PageBreak()]

# ---------------------------------------------------------------- 1
s += [P("1. Executive summary", "h1"),
      P("We built the architecture from the project plan, scoped to <b>fully AI-generated video</b>, running entirely on local models and a "
        "single 6 GB GPU: forensic tools, a calibrated fusion model that produces the verdict, a LangGraph agent with a local LLM planner, "
        "retrieval (a forensic knowledge base and a case memory), a VLM inspector, and a cited report generator with a guardrail. "
        "It has a command-line interface and a Gradio demo."),
      table([["Protocol", "AUC", "Result", "92 % target met?"],
             ["Leave-one-generator-out, 15 generators, macro average", f"{LG['auc']:.3f}", f"{pct(LG['bal_acc'])} balanced acc", "<font color='#1e7a4f'><b>Yes</b></font>"],
             ["Four generators held out together (3 seeds)", f"{SP['auc']:.3f}", f"{pct(SP['bal_acc'])} (± {100 * SP['std']:.1f})", "<font color='#b03a2e'><b>No</b></font>"],
             ["Reals from three non-GenVideo sources (held-out halves)", "", f"{pct(R2['all'])} false positives", "n/a"]], [86, 18, 42, 28]),
      Spacer(1, 3 * mm),
      P("All use a fixed 0.5 threshold and nothing was tuned on held-out data. Balanced accuracy is the mean of fake recall and real recall, "
        "because the held-out sets are not class-balanced. On the four-generator split Latte, 39 % of the held-out fakes, is caught only 49 % of the "
        "time; Veo 3, Wan 2 and Sora 2 are caught at 100, 95 and 91 %."),
      P("Honest assessment", "h2"),
      P("Frozen CLIP features detect fully generated video well across generators, but much of what they learn is 'looks like the training reals', not "
        "'was filmed by a camera': footage from an unfamiliar real source is mostly called fake, and training on one new source does not transfer to another. "
        "Recompression and noise augmentation fixed the earlier collapse under heavy compression. Fusion beats every single tool. The agentic layers work "
        "but earn little: the LLM planner matches a hand-written rule policy, retrieval adds nothing measurable, and the VLM failed validation (inverted AUC 0.07). "
        "The report guardrail is numerically faithful but needed an extra rule against over-generalisation."), CondPageBreak(70 * mm)]

# ---------------------------------------------------------------- 2
s += [P("2. What was asked, and what was delivered", "h1"),
      table([["Request", "Delivered"],
             ["Full README", "README.md, rewritten for the final system and results"],
             ["Build the entire system", "All architecture components implemented and evaluated, except the items in section 8"],
             ["Final accuracy of at least 92 %", f"Met under leave-one-generator-out ({pct(LG['bal_acc'])}); <b>not</b> met on the four-generator split ({pct(SP['bal_acc'])})"],
             ["Install CUDA and use the GPU", "User-space CUDA 13.4 toolkit (no root); llama.cpp rebuilt with CUDA; LLM and VLM on the GPU"],
             ["Improve the system", "Multi-layer CLIP tools, second window, recompression and noise augmentation, three new real sources; DINOv2 and nested-CV tool selection tried and not adopted"],
             ["Next steps 1 to 6 (9 November)", "New real sources and their false-positive rate; Latte diagnostic; noise augmentation and unseen-codec robustness on 320 clips; "
              "nested-CV fusion selection; ablations, reports, figures and documents rerun on the deployed model; repository under git"],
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
      P("<b>Training data.</b> GenVideo training clips; the training halves of Pexels, HMDB51 and Something-Something v2 reals; one recompression or resampling "
        "copy (H.264 at two strengths, 0.5× downscale, crop, double compression, low-resolution resample) for half of the GenVideo training clips, and a "
        "noise + H.264 copy for a further sixth. Blur is deliberately left out so that it can serve as an unseen control."),
      P("<b>Fusion.</b> Logistic regression over tool logits, one model per subset of tools so skipped tools are handled exactly, fitted on out-of-fold "
        "scores in which each group of generators is scored by tools that never saw it. The 0.5 threshold therefore reflects behaviour on unseen generators. "
        "No LLM can change the verdict."),
      P("<b>Agent.</b> A LangGraph state machine (plan, run initial tools, assess, act, finalize) with three policies: run-all, scripted rules, and a local-LLM "
        "planner. It escalates when the probability is between 0.25 and 0.75 or the tools disagree by more than 0.5; actions come from a fixed enum chosen "
        "by Qwen3-4B with JSON-schema-constrained decoding, falling back to the scripted policy on invalid output; the budget is 12 tool calls and 180 s."),
      P("<b>Retrieval.</b> A 25-chunk hand-written forensic knowledge base (embedded Qdrant, bge-small, BM25, reciprocal-rank fusion) and a case memory built from "
        "training-split fakes only. <b>Report.</b> A template fills the verdict and probability; Qwen3-4B writes the claims; the guardrail requires valid citations, "
        "matching numbers and no universal quantifiers."),
      P("<b>Hardware.</b> Qwen3-4B and Qwen2.5-VL-3B (4-bit GGUF) on a 6 GB RTX 3060 laptop GPU, one local model in VRAM at a time. The agent takes about "
        "1.7 s per clip and a report about 7.5 s."), CondPageBreak(70 * mm)]

# ---------------------------------------------------------------- 4 data
s += [P("4. Data and evaluation protocol", "h1"),
      table([["Source", "Clips", "Used as"],
             ["GenVideo, 10 shards of the public mirror", "12,015 (6,053 real; 5,962 fake from 10 generators)", "train / val / test"],
             ["Sora 2, Veo 3, Kling, Wan 2, HunyuanVideo", "302 / 314 / 300 / 300 / 1,517", "unseen-generator fakes"],
             ["Pexels stock footage", "575 real", "317 train / 258 held out"],
             ["HMDB51 film and web clips", "1,000 real", "498 train / 502 held out"],
             ["Something-Something v2 phone clips", "1,000 real", "506 train / 494 held out"],
             ["<b>Total</b>", "<b>17,323</b>", ""]], [70, 70, 34]),
      Spacer(1, 2 * mm),
      P("<b>Splits.</b> GenVideo reals are split 70 / 10 / 20; GenVideo fakes are split per generator except Pika and Latte, which are held out entirely; the five "
        "modern generators are held out entirely. Held-out fakes are scored against the held-out GenVideo test reals. Each new-source real clip is assigned to a "
        "training half or a held-out half ('test2') by a hash of its path; test2 is never trained on and is reported separately. GenVidBench, DeeperForensics-1.0 and "
        "FaceForensics++ were deferred."),
      *B(["<b>Leave-one-generator-out (LOGO):</b> each of 15 generators is held out in turn; tools train on the other 14; fusion is calibrated on inner "
          "leave-generator-out scores. One run, no seed repeats.",
          "<b>System split:</b> Sora 2, Veo 3, Latte and Wan 2 held out together from tools, fusion and case memory; 3 training seeds.",
          "<b>Leave-one-real-source-out:</b> one new real source removed from training entirely, to measure a source never seen.",
          "<b>Metrics:</b> AUC, balanced accuracy at 0.5, false-positive rate on reals, ECE, and 95 % bootstrap confidence intervals. Nothing is tuned on held-out data."]),
      P("5. Results", "h1"), P("5.1 Leave-one-generator-out (the headline protocol)", "h2"),
      table([["Tool", "AUC", "Fake recall", "Real recall", "Balanced acc", "ECE"]] +
            [[("<b>Fusion (deployed)</b>" if k == "fusion_all" else k), f"{m['auc']:.3f}", pct(m["tpr"]), pct(m["tnr"]), pct(m["bal_acc"]), f"{m['ece']:.3f}"]
             for k in ("clip_univfd", "synth_video", "temporal_head", "ml_univfd", "ml_head", "temporal", "frequency", "fusion_all") for m in [macro(v2, k)]] +
            [[f"<i>{n}</i>", f"{m['auc']:.3f}", pct(m["tpr"]), pct(m["tnr"]), pct(m["bal_acc"]), f"{m['ece']:.3f}"]
             for n, src, k in (("Fusion, augmentation-only (GenVideo reals)", va, "fusion_all"), ("Fusion, no augmentation", vn, "fusion_all"), ("Fusion, first system", v1, "fusion"))
             for m in [macro(src, k)]], [58, 16, 24, 24, 30, 18]),
      Spacer(1, 2 * mm),
      P(f"Thirteen of 15 generators reach 97.4 to 99.4 %; cog reaches {pct(v2['cog']['fusion_all']['bal_acc'])}. <b>Latte is the exception at {pct(v2['Latte']['fusion_all']['bal_acc'])}</b> "
        f"(augmentation-only {pct(va['Latte']['fusion_all']['bal_acc'])}, first system {pct(v1['Latte']['fusion']['bal_acc'])}). Adding the new real sources costs "
        f"{100 * (macro(va, 'fusion_all')['bal_acc'] - LG['bal_acc']):.1f} point of macro accuracy, almost all of it on Latte and cog. Across the 15 folds the false-positive rate on the "
        f"new-source held-out reals is {pct(logo_r2['all'])} (Pexels {pct(logo_r2['pexels'])}). Per-generator numbers are in Appendix A.")]
s += [Image("docs/figures/logo_per_generator.png", width=150 * mm, height=150 * mm * 5.2 / 7.5),
      P("Figure 2. Balanced accuracy per held-out generator: first system, augmentation-only model and deployed model.", "note"), CondPageBreak(70 * mm)]

# ---------------------------------------------------------------- 5.2 ...
s += [P("5.2 Four generators held out together (3 seeds)", "h2"),
      table([["System", "AUC", "Balanced acc", "New-source FPR"],
             ["synth_video alone (best AUC)", f"{sp_tool('synth_video')['auc']:.3f}", pct(sp_tool('synth_video')['bal_acc']), ""],
             ["temporal_head alone (best balanced acc)", f"{sp_tool('temporal_head')['auc']:.3f}", pct(sp_tool('temporal_head')['bal_acc']), ""],
             ["Fusion, first system", "0.986", "89.0 ± 0.1 %", ""],
             ["Fusion, no augmentation", "0.991", "89.8 ± 0.1 %", pct(r2n_all)],
             ["Fusion, augmentation-only", "0.991", "90.8 ± 0.1 %", pct(r2a_all)],
             ["<b>Fusion, deployed (7 tools)</b>", f"<b>{SP['auc']:.3f}</b>", f"<b>{pct(SP['bal_acc'])} ± {100 * SP['std']:.1f}</b>", f"<b>{pct(R2['all'])}</b>"]], [74, 24, 38, 38]),
      Spacer(1, 2 * mm),
      P("Per generator (seed 0, fusion), fake recall at 0.5: Veo 3 100 %, Wan 2 95.3 %, Sora 2 91.4 %, <b>Latte 49.0 %</b>, with 1.1 % false alarms on GenVideo reals "
        "(augmentation-only: 100, 97.0, 91.4 and 62.2 %). At 596 clips Latte is 39 % of the held-out fakes and dominates this split. The deployed model is 2.6 points "
        "below the augmentation-only model here; that is the price of cutting the new-source false-positive rate by a factor of four, which we consider worth paying."),
      P("5.3 Real video from new sources", "h2"),
      table([["Model (test2 halves)", "Pexels", "HMDB51", "SSv2", "All new"],
             ["No augmentation (no new source seen)", pct(r2n['pexels']), pct(r2n['hmdb51']), pct(r2n['ssv2']), pct(r2n_all)],
             ["Augmentation-only (no new source seen)", pct(r2a['pexels']), pct(r2a['hmdb51']), pct(r2a['ssv2']), pct(r2a_all)],
             ["<b>Deployed (all three seen; 3 seeds)</b>", f"<b>{pct(R2['pexels'])}</b>", f"<b>{pct(R2['hmdb51'])}</b>", f"<b>{pct(R2['ssv2'])}</b>", f"<b>{pct(R2['all'])}</b>"]] +
            [[f"Trained without {n}", pct(L['pexels']), pct(L['hmdb51']), pct(L['ssv2']), pct(L['all'])] for n, L in LSOO.items()], [70, 26, 26, 26, 26]),
      Spacer(1, 2 * mm),
      *B(["<b>Trained on GenVideo reals only, the detector had learned 'GenVideo-style real', not 'real'.</b> Pexels stock footage (clean, high resolution, slow camera "
          "moves) is almost all called fake, with median probability 0.998.",
          "<b>Training on a source largely fixes that source</b>, but <b>leaving a source out returns its rate almost to the untrained level</b> (Pexels 95.7 %, SSv2 24.5 %, "
          "HMDB51 6.0 %). Real-video diversity, not more GenVideo data, is the bottleneck.",
          "Pexels stays at about 36 % even after training on 317 of its clips. Leave-one-source-out rows are one seed, without noise augmentation."]),
      P("5.4 Why Latte is missed: the resampling-history test", "h2"),
      table([["Condition (150 clips each)", "Flagged fake", "Median p"]] +
            [[n, pct(lp[a]['flagged_fake']) + " to " + pct(lp[b]['flagged_fake']), f"{lp[a]['median_p']:.3f} to {lp[b]['median_p']:.3f}"] for n, a, b in
             (("GenVideo reals to re-encoded like Latte", "real", "real_native256"), ("Sora 2 / Veo 3 / Wan 2 to re-encoded like Latte", "fake", "fake_native256"),
              ("Latte to upscaled to 640 px, 24 fps", "latte", "latte_upscaled"), ("Pexels reals to re-encoded like GenVideo reals", "pexels", "pexels_as_gv"))], [92, 42, 40]),
      Spacer(1, 2 * mm),
      P("Latte clips are native 256×256 at 8 fps, while GenVideo reals are downscaled from 640×360. Giving reals Latte's history does not make them look fake, giving other "
        "fakes Latte's history does not hide them, and giving Latte a real-like history makes it <i>harder</i> to catch. The resampling-history hypothesis of the 1 November "
        "report is <b>rejected</b>: Latte is missed for what it shows. Likewise, re-encoding Pexels exactly like GenVideo reals still leaves 81 % flagged. "
        "(Augmentation-only model.)"),
      P("5.5 Shortcut checks", "h2"),
      table([["Baseline (same LOGO protocol, GenVideo)", "AUC", "Balanced acc"],
             ["Raw container metadata only (fps, size, duration, bitrate, codec)", "<b>1.000</b>", "92.8 %"],
             ["Low-level appearance of the normalised frames (colour, sharpness, edges)", "0.797", "72.3 %"],
             ["Fusion detector (augmentation-only)", "0.998", "97.2 %"]], [110, 24, 40]),
      Spacer(1, 2 * mm),
      P("Raw metadata alone classifies perfectly, so results on native files would be meaningless; the normalised protocol is mandatory. Simple appearance "
        "statistics of the normalised frames still reach AUC 0.80, so part of the separability is style or content; section 5.3 shows the consequence. "
        "(Not rerun on the deployed model.)"),
      P("5.6 What was tried to improve the system", "h2"),
      table([["Change", "Outcome"],
             ["Second backbone (DINOv2-B)", "<b>Dropped.</b> Weaker across generators (AUC 0.92 vs 0.985), more false positives (3.5 to 4.3 %), no fusion gain"],
             ["Second analysis window (2 s)", "Negligible: +0.001 to +0.002 AUC per tool; fusion unchanged"],
             ["Intermediate-layer CLIP features", "<b>Kept.</b> Fusion AUC 0.987 to 0.991 on the split; LOGO 96.6 to 97.3 %"],
             ["Recompression augmentation", "<b>Kept.</b> Heavy-compression fake recall 46 to 52 % to 72 to 80 %; split 89.8 to 90.8 %"],
             ["Noise augmentation (blur kept unseen)", "<b>Kept.</b> Noise recall 87.5 to 96.2 %; nothing else measurably changed"],
             ["New real sources in training", f"<b>Kept.</b> New-source false positives {pct(r2a_all)} to {pct(R2['all'])}; split 90.8 to {pct(SP['bal_acc'])}; LOGO 97.2 to {pct(LG['bal_acc'])}"],
             ["Fusion tools chosen by nested CV", f"<b>Not adopted.</b> {pct(SEL['bal_acc'])} vs {pct(SP['bal_acc'])} on the split; {pct(macro(v2, 'fusion_selected')['bal_acc'])} vs {pct(LG['bal_acc'])} under LOGO"]], [52, 122]),
      CondPageBreak(80 * mm),
      P("5.7 System ablations (full held-out split, 2,671 clips, deployed model)", "h2"),
      table([["Configuration", "AUC [95 % CI]", "Balanced acc", "Tool calls"]] +
            [[n, f"{abl[k]['auc']:.3f} [{abl[k]['auc_ci'][0]:.3f}, {abl[k]['auc_ci'][1]:.3f}]", pct(abl[k]["bal_acc"]), f"{abl[k]['mean_calls']:.1f}" + (f" ({100 * abl[k]['escalation_rate']:.0f} % escalated)" if k == "scripted_agent" else "")]
             for n, k in (("Best single tool (synth_video)", "best_single"), ("Tools only (7 tools, first window)", "tools_only"), ("Tools only, two windows", "tools_only_2win"),
                          ("+ case memory", "+rag"), ("Scripted agent", "scripted_agent"))], [66, 52, 26, 30]),
      Spacer(1, 2 * mm),
      table([["200-clip subset", "AUC", "Balanced acc", "Tool calls", "s / video"]] +
            [[n, f"{abl_llm[k]['auc']:.3f}", pct(abl_llm[k]["bal_acc"]), f"{abl_llm[k]['mean_calls']:.1f}", f"{abl_llm[k]['wall_s_per_video']:.2f}"]
             for n, k in (("Tools only, two windows", "tools_only_2win"), ("Scripted agent", "scripted_agent"), ("<b>LLM agent (Qwen3-4B, GPU)</b>", "full_agent"))], [70, 22, 30, 26, 26]),
      Spacer(1, 2 * mm),
      *B([f"<b>RQ1, fusion vs best single tool:</b> yes. +{abl['tools_only_2win']['auc'] - abl['best_single']['auc']:.3f} AUC and "
          f"+{100 * (abl['tools_only_2win']['bal_acc'] - abl['best_single']['bal_acc']):.1f} points of balanced accuracy over synth_video on the split, with non-overlapping intervals; "
          f"+{100 * (LG['bal_acc'] - macro(v2, 'ml_head')['bal_acc']):.1f} point over the best single tool under LOGO.",
          f"<b>RQ2, LLM agent vs run-all and rules:</b> {RQ2}",
          "<b>RQ3, retrieval:</b> case memory adds no measurable accuracy. The 200-clip subset is small and is not a claim about the target."]),
      CondPageBreak(70 * mm)]

# ---------------------------------------------------------------- robustness
rn = list(rob3)
s += [P("5.8 Robustness (RQ5)", "h2"),
      table([["Perturbation", "First system AUC / recall (n=100)", "Augmentation-only AUC / recall", "Deployed AUC", "Deployed fake recall", "Deployed real recall"]] +
            [[n.replace("_", " ") + (" *" if rob3[n].get("unseen") else ""),
              (f"{rob1[n]['auc']:.3f} / {100 * rob1[n]['tpr']:.0f} %" if n in rob1 else "–"), f"{robA[n]['auc']:.3f} / {100 * robA[n]['tpr']:.1f} %",
              f"{rob3[n]['auc']:.3f}", f"{100 * rob3[n]['tpr']:.1f} %", f"{100 * rob3[n]['tnr']:.1f} %"] for n in rn],
            [30, 34, 34, 22, 27, 27]),
      Spacer(1, 2 * mm),
      P("Deployed and augmentation-only: 160 held-out fakes (40 each from Sora 2, Veo 3, Latte, Wan 2) and 160 GenVideo test reals, scored on identical perturbed clips; "
        "* = no augmentation family covers it. AUC stays at 0.980 or above everywhere. Heavy H.264 (CRF 35) and double compression still cost about ten points of recall at "
        "the fixed threshold, against 46 and 52 % before augmentation. Noise augmentation lifts noise recall from 87.5 to 96.2 % (model with new reals but no noise copies). "
        "The 92 to 78 % fall in noise recall reported earlier on 100 clips does not reproduce on 320 clips and was sampling noise.")]
s += [Image("docs/figures/robustness.png", width=165 * mm, height=165 * mm * 4.2 / 10), P("Figure 3. AUC and fake recall under perturbation; shaded perturbations were never seen in augmentation.", "note"),
      P("5.9 Retrieval, VLM and reports (RQ3, RQ4)", "h2"),
      *B([f"<b>Retrieval.</b> Twenty-four queries written by the authors alongside the knowledge base: recall@3 is 1.00 for dense, BM25 and hybrid; BM25 reaches recall@1 of "
          f"{ret['bm25']['recall@1']:.2f}. The set is saturated and cannot discriminate between retrievers; the numbers are optimistic.",
          f"<b>VLM inspector.</b> On {vlm['n']} clips its anomaly score gives <b>AUC {vlm['auc']:.2f}</b> (95 % CI {vlm['auc_ci'][0]:.2f} to {vlm['auc_ci'][1]:.2f}), inverted: it flagged all 15 "
          "real clips and only 3 of 15 fakes, often describing 'normal anatomy' as an anomaly. It is kept out of the fused probability, is off by default and must not be "
          "presented as evidence. (Model-independent; measured on CPU before the GPU build and not rerun.)",
          f"<b>Reports (deployed model).</b> {rep['raw']} claims on {rep['videos']} clips. {rep['dropped_invalid_citation']} had invalid citations and {rep['dropped_number']} mismatched "
          f"numbers; <b>{rep['dropped_overgeneralisation']} ({pct(rep['dropped_overgeneralisation'] / rep['raw'])}) were removed for over-generalisation</b> ('all frames' when only "
          f"three were listed); {rep['kept']} remained, {rep['mean_report_seconds']:.1f} s per report. Reports restate tool scores with little interpretation. Semantic faithfulness "
          "is unmeasured: a keyword check for direction errors gave mostly false positives and was discarded."]), CondPageBreak(70 * mm)]

# ---------------------------------------------------------------- engineering, not done, limits, next
s += [P("6. Engineering notes", "h1"),
      *B(["<b>GPU.</b> No root and no CUDA compiler were available. A user-space CUDA 13.4 toolkit and gcc 14 were installed with micromamba and llama.cpp was rebuilt against "
          "them. The LLM agent went from 7.8 s to 1.7 s per clip.",
          "<b>Memory.</b> Two heavy jobs at once exhausted the 15 GB of RAM and killed both, twice. Augmented training first needed 9.6 GB; it now streams feature chunks "
          "(bit-identical results) and peaks at 7.7 to 9.0 GB. Run one job at a time.",
          "<b>Network.</b> Roughly 0.2 to 1 MB/s throughout; this, not compute, dominated the schedule. One shard needed HF_HUB_DISABLE_XET=1 to download.",
          "<b>Credentials.</b> A Hugging Face token pasted in chat was used only as an environment variable and never written to a file; it should be revoked.",
          "<b>Bugs found and fixed during evaluation.</b> A knowledge-base parser that loaded 1 chunk of 25 (invalidating a first report run, which was rerun); a shortcut in the first "
          "synthetic model (resolution, frame rate, letterbox) removed by normalisation; processes killed by a pgrep pattern matching its own shell.",
          "<b>Tests.</b> 37 unit tests pass: 17 from the earlier face-swap phase and 20 for the synthetic track (metrics, normalisation, knowledge-base parsing, guardrail rules, "
          "templated verdict, agent control flow, generator-disjoint splits). The trained models, augmentation and real-source scripts, and LLM prompts are not unit tested."]),
      P("7. Limitations that bound every claim", "h1"),
      *B(["<b>Unseen real sources.</b> A real source never seen in training is flagged at up to 96 % (Pexels); three new sources are not coverage of real-world footage.",
          "<b>Style and content bias</b> (appearance-only AUC 0.80; the Pexels errors survive re-encoding).",
          f"<b>Protocol dependence:</b> {pct(LG['bal_acc'])} (LOGO) versus {pct(SP['bal_acc'])} (four held out). Latte is the consistent failure and got worse with new reals.",
          "<b>Reused test reals</b> in every fold (1,159 GenVideo, 1,254 new-source).",
          "<b>Single LOGO and leave-one-source-out runs</b>; the system split has 3 seeds.",
          "<b>Agent and retrieval contributions are small or null</b>; the VLM failed.",
          "<b>Authored knowledge base and queries</b>; optimistic retrieval numbers.",
          "<b>Not tested:</b> adversarial attacks, face swaps, audio, content after about 4 s, native files."]),
      P("8. Not implemented or not completed", "h1"),
      P("Face, audio, AV-sync and provenance tools (out of scope); Grad-CAM (replaced by a per-frame timeline); cross-encoder reranker (replaced by BM25 fusion); VLM features in fusion "
        "(VLM failed validation); 4 s windows; FastAPI, job queue and Docker; the deferred datasets (GenVidBench, DeeperForensics-1.0, FaceForensics++) and therefore the face-swap "
        "control; unit tests for the training, augmentation and real-source scripts."),
      P("9. Recommended next steps, in order of value", "h1"),
      *[Paragraph(t, S["bullet"], bulletText=f"{i}.") for i, t in enumerate([
          "More real-video diversity, chosen to be unlike the current four sources (broadcast, drone, screen recordings, smartphone HDR, film), with leave-one-source-out reporting as the standard metric.",
          "Calibrate per deployment domain: a small labelled sample of the target footage, used only to set the threshold.",
          "Latte-like generators: collect more short, low-resolution, low-motion fakes so the detector does not learn that small and static means real.",
          "Repeat LOGO and leave-one-source-out with several seeds and add per-generator intervals.",
          "Replace the LLM planner with the scripted policy, or give it a decision it can influence (for example, flagging out-of-distribution footage, which is exactly the Pexels failure).",
          "Add a semantic faithfulness check for reports, or constrain the LLM to interpretation only.",
          "Drop the VLM from the paper's claims unless a larger model validates."], 1)],
      P("10. Deliverables and reproduction", "h1"),
      table([["Item", "Location"],
             ["Code", "deepfake/, scripts/ (git repository)"],
             ["Trained systems", "models/system2.joblib (deployed); system2_aug, system2_real2, system2_noaug (comparisons); models/system.joblib (first system)"],
             ["Results and logs", "runs/*.json, runs/logs/, sample reports in runs/reports2/"], ["Figures", "docs/figures/"],
             ["Documents", "README.md, docs/FINAL_REPORT.md, docs/paper.md (author names and licence are TBD), this PDF"]], [40, 134]),
      Spacer(1, 3 * mm),
      P("Run heavy jobs one at a time. The full command list, including environment variables, is in README section 7. Main steps:", "body"),
      Paragraph("python scripts/extract_real2.py &nbsp;&nbsp;# append new real sources + features<br/>"
                "python scripts/extract_augml.py base &amp;&amp; python scripts/extract_augml.py noise<br/>"
                "USE_AUG=1 USE_AUG_NOISE=1 python scripts/system2.py system &nbsp;&nbsp;# 3 seeds, writes models/system2.joblib<br/>"
                "USE_AUG=1 USE_AUG_NOISE=1 python scripts/system2.py logo &nbsp;&nbsp;# about 90 min<br/>"
                "python scripts/run_ablation2.py 0 0 best_single,tools_only,tools_only_2win,+rag,scripted_agent _full<br/>"
                "python scripts/run_ablation2.py 25 100 tools_only_2win,scripted_agent,full_agent _llm<br/>"
                "MODELS=aug=...,real2=...,noise=... python scripts/robustness2.py 40 160 runs/robustness3.json<br/>"
                "python scripts/latte_probe.py 150 &amp;&amp; python scripts/eval_reports2.py 30<br/>"
                "python scripts/make_figures.py &amp;&amp; python scripts/make_report_pdf.py", S["code"]),
      P("Analyse one video: python -m deepfake.cli analyze path/to/video.mp4 --policy llm", "body"), CondPageBreak(70 * mm)]

# ---------------------------------------------------------------- appendix
gens = sorted(v2)
s += [P("Appendix A. Per-generator leave-one-generator-out results", "h1"),
      table([["Held-out generator", "First: bal. acc", "Aug-only: bal. acc", "Deployed: AUC", "Deployed: fake recall", "Deployed: real recall", "Deployed: bal. acc"]] +
            [[g, pct(v1[g]["fusion"]["bal_acc"]), pct(va[g]["fusion_all"]["bal_acc"]), f"{v2[g]['fusion_all']['auc']:.3f}", pct(v2[g]["fusion_all"]["tpr"]), pct(v2[g]["fusion_all"]["tnr"]),
              (f"<font color='#b03a2e'><b>{pct(v2[g]['fusion_all']['bal_acc'])}</b></font>" if v2[g]["fusion_all"]["bal_acc"] < 0.92 else pct(v2[g]["fusion_all"]["bal_acc"]))] for g in gens],
            [30, 22, 24, 22, 26, 26, 24]),
      Spacer(1, 2 * mm),
      P("Fusion at the fixed 0.5 threshold. 'First' is the CLIP-only system trained on the first window; 'aug-only' adds multi-layer CLIP tools, a second window and "
        "recompression augmentation; 'deployed' also trains on new real sources and noise copies. Values below 92 % are highlighted. One run per generator; no confidence intervals.", "note"),
      P("Appendix B. Glossary", "h1"),
      table([["Term", "Meaning"],
             ["Balanced accuracy", "Mean of fake recall and real recall; unaffected by how many fakes versus reals the test set has"],
             ["AUC", "Probability that a random fake is scored above a random real; measures ranking, independent of the threshold"],
             ["ECE", "Expected calibration error; how far stated probabilities are from observed frequencies"],
             ["FPR", "False-positive rate: share of real clips called fake"],
             ["LOGO", "Leave-one-generator-out: train on all generators but one, test on the held-out one"],
             ["test2", "The held-out halves of the three new real sources; never trained on"],
             ["Fusion", "The calibrated classifier over tool scores that produces the verdict and probability"],
             ["Normalised pipeline", "Identical frame sampling, crop, resize and JPEG for every clip, removing format shortcuts"]], [40, 134])]

OUT.parent.mkdir(exist_ok=True)
doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=20 * mm,
                        title="Agentic Detection of Fully AI-Generated Video: Final Report", author="TBD", subject="Final project report")
doc.build(s, onFirstPage=lambda c, d: None, onLaterPages=footer)
print("wrote", OUT)
