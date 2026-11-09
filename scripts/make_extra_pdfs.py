"""Three PDFs from the measured results: docs/Graphs.pdf, docs/Limitations.pdf, docs/References_and_Data.pdf (+ docs/figures/g*.png).
All numbers come from runs/ via scripts/results_final.py (deployed model = recompression + noise augmentation + new real sources)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.results_final import *          # noqa: F401,F403
from scripts.results_final import J

FD = Path("/usr/share/fonts/noto")
for name, f in (("NS", "NotoSans-Regular"), ("NS-B", "NotoSans-Bold"), ("NS-I", "NotoSans-Italic"), ("NS-BI", "NotoSans-BoldItalic"), ("NM", "NotoSansMono-Regular")):
    pdfmetrics.registerFont(TTFont(name, str(FD / f"{f}.ttf")))
pdfmetrics.registerFontFamily("NS", normal="NS", bold="NS-B", italic="NS-I", boldItalic="NS-BI")

FIG = Path("docs/figures"); FIG.mkdir(parents=True, exist_ok=True)
abl_cpu = J("ablation_llm.json"); sysev = E; rep2 = rep
man = pd.read_csv("data/manifest/synthetic.csv")
BLUE, LBLUE, RED, GREEN, GREY, NAVY, AMBER = "#2f5f9e", "#9db4d1", "#b03a2e", "#1e7a4f", "#5b6573", "#1b2a41", "#b9770e"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10.5, "axes.titleweight": "bold"})
GENS = sorted(v2, key=lambda g: v2[g]["fusion_all"]["bal_acc"])
mac = lambda k, q: macro(v2, k)[q]
SAVE = lambda fig, n: (fig.tight_layout(), fig.savefig(FIG / n, dpi=170), plt.close(fig))
pre = lambda x: f"{100 * x:.1f}%"
figs = []                                                         # (file, title, shows, how-to-read)

# ---------------------------------------------------------------- charts
fig, ax = plt.subplots(figsize=(7.2, 5.0)); y = np.arange(len(GENS))
ax.barh(y + .27, [100 * v1[g]["fusion"]["bal_acc"] for g in GENS], .27, color="#c9d6e8", label="first system")
ax.barh(y, [100 * va[g]["fusion_all"]["bal_acc"] for g in GENS], .27, color=LBLUE, label="augmentation-only")
ax.barh(y - .27, [100 * v2[g]["fusion_all"]["bal_acc"] for g in GENS], .27, color=BLUE, label="deployed")
ax.axvline(92, color=RED, ls="--", lw=1, label="92% target"); ax.set_yticks(y); ax.set_yticklabels(GENS); ax.set_xlim(60, 100); ax.set_xlabel("balanced accuracy at threshold 0.5 (%)")
ax.set_title("Leave-one-generator-out: each generator held out"); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=4, frameon=False, fontsize=8); SAVE(fig, "g01_logo_balacc.png")
figs.append(("g01_logo_balacc.png", "Accuracy on each unseen generator", "Fusion balanced accuracy when one generator is held out of training and used only for testing: first system, augmentation-only model, and the deployed model (which also trains on new real sources).",
             f"Bars to the right are better; the dashed line is the 92% target. Latte is the one generator below it, and it fell from {pre(va['Latte']['fusion_all']['bal_acc'])} to {pre(v2['Latte']['fusion_all']['bal_acc'])} when new real sources were added."))

fig, ax = plt.subplots(figsize=(7.2, 4.4)); x = np.arange(len(GENS)); g = [v2[k]["fusion_all"] for k in GENS]
ax.bar(x - .2, [100 * a["tpr"] for a in g], .4, color=BLUE, label="fake recall (fakes caught)"); ax.bar(x + .2, [100 * a["tnr"] for a in g], .4, color=GREEN, label="real recall (GenVideo reals passed)")
ax.set_xticks(x); ax.set_xticklabels(GENS, rotation=55, ha="right"); ax.set_ylim(30, 101); ax.set_ylabel("%"); ax.set_title("Fake recall and real recall per held-out generator (deployed)")
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.42), ncol=2, frameon=False); SAVE(fig, "g02_recall_split.png")
figs.append(("g02_recall_split.png", "Two kinds of correct", "Fake recall (share of generated videos flagged) and real recall (share of GenVideo real videos passed), per held-out generator.",
             f"Real recall is about 98 to 99% everywhere. The lowest bars are fake recall for Latte ({pre(v2['Latte']['fusion_all']['tpr'])}) and cog ({pre(v2['cog']['fusion_all']['tpr'])}); the other generators are at 96% or above."))

tools = ["clip_univfd", "synth_video", "temporal_head", "ml_univfd", "ml_head", "temporal", "frequency", "fusion_all"]
lab = {"fusion_all": "FUSION", "clip_univfd": "clip_univfd", "synth_video": "synth_video", "temporal_head": "temporal_head", "ml_univfd": "ml_univfd", "ml_head": "ml_head", "temporal": "temporal (flow)", "frequency": "frequency"}
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.8), sharey=True); yy = np.arange(len(tools))[::-1]
a.barh(yy, [100 * mac(t, "bal_acc") for t in tools], color=[RED if t == "fusion_all" else BLUE for t in tools]); a.set_xlim(55, 100); a.set_title("Balanced accuracy (%)"); a.set_yticks(yy); a.set_yticklabels([lab[t] for t in tools])
b.barh(yy, [mac(t, "auc") for t in tools], color=[RED if t == "fusion_all" else BLUE for t in tools]); b.set_xlim(.6, 1.0); b.set_title("AUC")
for ax_, vals, fmt in ((a, [100 * mac(t, "bal_acc") for t in tools], "{:.1f}"), (b, [mac(t, "auc") for t in tools], "{:.3f}")):
    for yi, v in zip(yy, vals): ax_.text(v, yi, " " + fmt.format(v), va="center", fontsize=8)
fig.suptitle("Every tool and the fusion, averaged over 15 held-out generators", fontsize=10.5, fontweight="bold"); SAVE(fig, "g03_tools.png")
figs.append(("g03_tools.png", "Tools versus fusion", "Macro-average balanced accuracy and AUC of each tool and of the fused verdict across the 15 leave-one-generator-out runs (deployed model).", "Fusion (red) is highest on both measures. The flow and frequency tools are weak alone; the CLIP-based tools carry the result."))

fig, ax = plt.subplots(figsize=(7.2, 3.8)); ks = ["synth_video", "clip_univfd", "temporal_head", "ml_univfd", "ml_head", "fusion_all"]
seeds = [s for s in sysev if s.isdigit()]; m = [100 * np.mean([sysev[s][k]["bal_acc"] for s in seeds]) for k in ks]; sd = [100 * np.std([sysev[s][k]["bal_acc"] for s in seeds]) for k in ks]
ax.bar(range(len(ks)), m, yerr=sd, color=[RED if k == "fusion_all" else BLUE for k in ks], capsize=3); ax.set_xticks(range(len(ks))); ax.set_xticklabels([lab[k] for k in ks], rotation=20, ha="right")
ax.set_ylim(75, 95); ax.axhline(92, color=RED, ls="--", lw=1); ax.set_ylabel("balanced accuracy (%)"); ax.set_title("Stress test: Sora 2, Veo 3, Latte and Wan 2 removed together (3 seeds)")
for i, v in enumerate(m): ax.text(i, v + .6, f"{v:.1f}", ha="center", fontsize=8)
SAVE(fig, "g04_system_split.png")
figs.append(("g04_system_split.png", "The harder four-generator test", "Balanced accuracy of each tool and the fusion when four generators are withheld at the same time; error bars are the spread over 3 training seeds.", "The fusion (red) is the best bar but sits below the 92% dashed line on this test."))

held = np.load("runs/system2_cache_noise.npz"); yh = man.label.values[held["held"]]; gh = man.generator.values[held["held"]]; S = held["S_fusion_all"]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.6), gridspec_kw={"width_ratios": [1, 1.2]})
a.hist(S[yh == 0], bins=25, range=(0, 1), color=GREEN, alpha=.75, label="real"); a.hist(S[yh == 1], bins=25, range=(0, 1), color=BLUE, alpha=.65, label="generated"); a.axvline(.5, color=RED, ls="--", lw=1)
a.set_yscale("log"); a.set_xlabel("fused probability of full AI generation"); a.set_ylabel("videos (log scale)"); a.set_title("Score distributions"); a.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.25), ncol=2)
gg = ["Veo3", "Wan2", "Sora2", "Latte"]; rec = [100 * float((S[gh == k] >= .5).mean()) for k in gg]
b.bar(gg, rec, color=[RED if k == "Latte" else BLUE for k in gg]); [b.text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=8.5) for i, v in enumerate(rec)]; b.set_ylim(0, 112); b.set_ylabel("fake recall at 0.5 (%)"); b.set_title("Held-out generators (stress test)")
SAVE(fig, "g05_scores_latte.png")
figs.append(("g05_scores_latte.png", "Score distributions and the Latte gap", "Left: fused probabilities for held-out GenVideo real and generated videos (log scale). Right: share of each held-out generator's fakes above the 0.5 threshold (seed 0).", "Real videos pile up near 0 and fakes near 1. Latte's fakes spread across the whole range, which is why only about half are caught."))

fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.6)); ck = ["best_single", "tools_only", "tools_only_2win", "+rag", "scripted_agent"]
cl = ["best single\ntool", "all tools", "all tools\n+2 windows", "+ case\nmemory", "scripted\nagent"]; lo = [abl[k]["auc"] - abl[k]["auc_ci"][0] for k in ck]; hi = [abl[k]["auc_ci"][1] - abl[k]["auc"] for k in ck]
a.errorbar(range(5), [abl[k]["auc"] for k in ck], yerr=[lo, hi], fmt="o", color=BLUE, capsize=4); a.set_xticks(range(5)); a.set_xticklabels(cl, fontsize=7.5); a.set_ylim(.955, .992); a.set_ylabel("AUC with 95% interval"); a.set_title("Accuracy")
b.bar(range(5), [abl[k]["mean_calls"] for k in ck], color=LBLUE); [b.text(i, abl[k]["mean_calls"] + .15, f"{abl[k]['mean_calls']:.1f}", ha="center", fontsize=8.5) for i, k in enumerate(ck)]
b.set_xticks(range(5)); b.set_xticklabels(cl, fontsize=7.5); b.set_ylabel("tool calls per video"); b.set_title("Cost"); SAVE(fig, "g06_ablation.png")
figs.append(("g06_ablation.png", "What the agent and extra layers add", "Left: AUC with 95% intervals for each configuration on the 2,671-clip held-out split (deployed model). Right: average tool calls per video.",
             "Every fused configuration beats the best single tool with non-overlapping intervals; case memory adds nothing; the scripted agent gets close to running everything with less than half the calls."))

fig, ax = plt.subplots(figsize=(6.4, 3.4)); nm = ["scripted agent", "LLM agent\n(CPU, first run)", "LLM agent\n(GPU)"]; vals = [abl_llm["scripted_agent"]["wall_s_per_video"], abl_cpu["full_agent"]["wall_s_per_video"], abl_llm["full_agent"]["wall_s_per_video"]]
ax.bar(nm, vals, color=[LBLUE, LBLUE, BLUE]); [ax.text(i, v + .15, f"{v:.2f} s", ha="center") for i, v in enumerate(vals)]; ax.set_ylabel("seconds per video"); ax.set_title("Agent speed per video"); SAVE(fig, "g07_speed.png")
figs.append(("g07_speed.png", "Speed of the agent", "Seconds per video for the rule-based agent, the LLM agent on CPU (first run) and on the GPU after the CUDA rebuild.", f"The GPU build is about {vals[1] / vals[2]:.1f} times faster than the CPU run; the rule-based agent needs no LLM at all."))

rn = list(rob3); fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.4), sharex=True)
for ax_, key, t in zip(axes, ("auc", "tpr", "tnr"), ("AUC", "fake recall at 0.5", "real recall at 0.5")):
    ax_.plot([i for i, n in enumerate(rn) if n in rob1], [rob1[n][key] for n in rn if n in rob1], "o--", color="#c9d6e8", label="first system (n=100)")
    ax_.plot(range(len(rn)), [robA[n][key] for n in rn], "o-", color=LBLUE, ms=3.5, label="augmentation-only")
    ax_.plot(range(len(rn)), [rob3[n][key] for n in rn], "o-", color=BLUE, ms=3.5, label="deployed")
    for i, n in enumerate(rn):
        if rob3[n].get("unseen"): ax_.axvspan(i - .4, i + .4, color="#f4d3d3", lw=0, zorder=0)
    ax_.set_xticks(range(len(rn))); ax_.set_xticklabels(rn, rotation=60, ha="right", rotation_mode="anchor", fontsize=6.5); ax_.set_title(t); ax_.set_ylim(.9 if key == "auc" else .4, 1.0 if key == "auc" else 1.02)
axes[0].legend(frameon=False, fontsize=6.5, loc="lower left"); fig.suptitle("Robustness (deployed and aug-only: 160 fake + 160 real; shaded = unseen in augmentation)", fontsize=9.5, fontweight="bold"); SAVE(fig, "g08_robustness.png")
figs.append(("g08_robustness.png", "Robustness to degradation", "AUC, fake recall and real recall after each of 12 perturbations; shaded perturbations are not covered by any augmentation family.",
             f"AUC (left) stays at 0.98 or above everywhere. Fake recall at the fixed threshold (middle) is lowest under heavy H.264 ({pre(rob3['h264_crf35']['tpr'])}) and double compression ({pre(rob3['double_comp']['tpr'])}), far above the first system."))

fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.4)); nm = ["raw file\nmetadata", "appearance of\nnormalised frames", "our detector\n(aug-only)"]
a.bar(nm, [1.000, .797, macro(va, "fusion_all")["auc"]], color=[RED, LBLUE, BLUE]); a.set_ylim(.5, 1.03); a.set_title("AUC"); [a.text(i, v + .01, f"{v:.3f}", ha="center") for i, v in enumerate([1.000, .797, macro(va, "fusion_all")["auc"]])]
b.bar(nm, [92.8, 72.3, 100 * macro(va, "fusion_all")["bal_acc"]], color=[RED, LBLUE, BLUE]); b.set_ylim(50, 105); b.set_title("Balanced accuracy (%)"); [b.text(i, v + 1, f"{v:.1f}", ha="center") for i, v in enumerate([92.8, 72.3, 100 * macro(va, "fusion_all")["bal_acc"]])]
for ax_ in (a, b): ax_.tick_params(axis="x", labelsize=8)
fig.suptitle("Shortcut checks: how much can be learned without looking for generation artifacts?", fontsize=10, fontweight="bold"); SAVE(fig, "g09_shortcuts.png")
figs.append(("g09_shortcuts.png", "Shortcut baselines", "Classifiers that see only raw container metadata, or only simple colour/sharpness/edge statistics of the normalised frames, under the same held-out-generator protocol (GenVideo only).",
             "Raw metadata separates the classes perfectly, which is why every result uses the normalised pipeline. Appearance alone reaches AUC 0.80; the detector is well above both."))

fig, ax = plt.subplots(figsize=(7.2, 3.6)); ece = [mac(t, "ece") for t in tools]; ax.bar(range(len(tools)), ece, color=[RED if t == "fusion_all" else BLUE for t in tools])
ax.set_xticks(range(len(tools))); ax.set_xticklabels([lab[t] for t in tools], rotation=25, ha="right"); ax.set_ylabel("expected calibration error (lower is better)"); ax.set_title("Calibration of each tool and of the fusion")
[ax.text(i, v + .004, f"{v:.3f}", ha="center", fontsize=8) for i, v in enumerate(ece)]; SAVE(fig, "g10_calibration.png")
figs.append(("g10_calibration.png", "Calibration", "Expected calibration error (15 bins) for each tool and the fused verdict, averaged over the 15 held-out generators.", "The multi-layer head and the fusion have among the lowest errors; the flow and frequency tools are poorly calibrated."))

grp = np.where(man.source_dataset.isin(["pexels", "hmdb51", "ssv2"]), "real: " + man.source_dataset, np.where(man.generator == "real", "real: GenVideo", man.generator))
cnts = pd.Series(grp).value_counts().sort_values(); order = list(cnts.index)
roles = {g: ("real" if g.startswith("real") else "seen in training" if ((grp == g) & (man.split.values == "train")).any() else "held out entirely") for g in order}
fig, ax = plt.subplots(figsize=(7.2, 4.8)); cmap = {"real": GREEN, "seen in training": BLUE, "held out entirely": RED}
ax.barh(order, cnts.values, color=[cmap[roles[g]] for g in order]); ax.set_xlabel("clips"); ax.set_title(f"Dataset composition ({len(man):,} clips)")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in cmap.values()], labels=list(cmap), frameon=False, loc="lower right"); SAVE(fig, "g11_data.png")
n_real = int((man.label == 0).sum())
figs.append(("g11_data.png", "What the data looks like", "Number of clips per source: real videos (GenVideo and three new sources), generators that appear in training splits, and generators held out of training entirely.",
             f"Real clips (green) are {n_real:,} of {len(man):,}; 2,575 of them come from Pexels, HMDB51 and Something-Something v2, half of each held out as 'test2'. Red bars are generators never trained on."))

fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.5)); a.bar(["written", "kept", "removed"], [rep2["raw"], rep2["kept"], rep2["dropped"]], color=[LBLUE, GREEN, RED])
[a.text(i, v + 2, str(v), ha="center") for i, v in enumerate([rep2["raw"], rep2["kept"], rep2["dropped"]])]; a.set_title(f"Report claims ({rep2['videos']} videos)"); a.set_ylim(0, 1.15 * rep2["raw"])
mm_ = ["dense", "bm25", "hybrid"]; xx = np.arange(3); b.bar(xx - .2, [ret[m_]["recall@1"] for m_ in mm_], .4, color=LBLUE, label="recall@1"); b.bar(xx + .2, [ret[m_]["recall@3"] for m_ in mm_], .4, color=BLUE, label="recall@3")
b.set_xticks(xx); b.set_xticklabels(mm_); b.set_ylim(0, 1.15); b.set_title("Retrieval on 24 queries"); b.legend(frameon=False, ncol=2, fontsize=8); SAVE(fig, "g12_reports_retrieval.png")
figs.append(("g12_reports_retrieval.png", "Reports and retrieval", "Left: claims the report writer produced, kept and removed by the guardrail (deployed model). Right: retrieval recall for dense, keyword (BM25) and hybrid search.",
             f"{rep2['dropped_invalid_citation']} claims had invalid citations and {rep2['dropped_number']} wrong numbers; the {rep2['dropped_overgeneralisation']} removed claims were over-generalisations. Retrieval is saturated on the authors' queries."))

fig, ax = plt.subplots(figsize=(5.6, 3.5)); rows = vlm["rows"]; sc_f = [r["score"] for r in rows if r["label"] == 1]; sc_r = [r["score"] for r in rows if r["label"] == 0]
ax.bar(["generated\n(15 clips)", "real\n(15 clips)"], [np.mean(sc_f), np.mean(sc_r)], color=[BLUE, GREEN]); [ax.text(i, v + .02, f"{v:.2f}", ha="center") for i, v in enumerate([np.mean(sc_f), np.mean(sc_r)])]
ax.set_ylim(0, 1.15); ax.set_ylabel("mean VLM anomaly score"); ax.set_title(f"VLM inspector: AUC {vlm['auc']:.2f} (inverted)"); SAVE(fig, "g13_vlm.png")

srcs = ["pexels", "hmdb51", "ssv2", "all"]; sl = ["Pexels", "HMDB51", "SSv2", "all new"]
rowsF = [("GenVideo reals only\n(aug-only)", r2a, LBLUE), ("deployed\n(all three seen)", R2, BLUE), ("trained without\nthat source", {s: LSOO[n][s] for s, n in zip(srcs[:3], ("Pexels", "HMDB51", "SSv2"))}, RED)]
fig, ax = plt.subplots(figsize=(7.2, 3.8)); xx = np.arange(4); w = .27
for j, (n, d, c) in enumerate(rowsF):
    vals = [100 * d.get(s, np.nan) for s in srcs]; ax.bar(xx + (j - 1) * w, vals, w, color=c, label=n.replace("\n", " "))
    [ax.text(i + (j - 1) * w, v + 1.5, f"{v:.0f}", ha="center", fontsize=7.5) for i, v in enumerate(vals) if np.isfinite(v)]
ax.set_xticks(xx); ax.set_xticklabels(sl); ax.set_ylim(0, 108); ax.set_ylabel("real clips called fake (%)"); ax.set_title("False positives on real video from new sources (held-out halves)")
ax.legend(frameon=False, fontsize=8, loc="upper right"); SAVE(fig, "g14_real_sources.png")
figs.append(("g14_real_sources.png", "Real video from sources not in GenVideo", "Share of held-out real clips from Pexels, HMDB51 and Something-Something v2 that the fused verdict calls fake: trained on GenVideo reals only; trained on half of all three sources (deployed); and trained on the other two only (leave-one-source-out).",
             "Without the new sources, nearly all Pexels stock footage and a third of SSv2 phone clips are called fake. Training on a source largely fixes it (blue), but a source left out stays almost as bad as never trained (red). This is the system's main limitation."))

conds = [("GenVideo reals", "real", "real_native256"), ("Sora 2/Veo 3/Wan 2", "fake", "fake_native256"), ("Latte", "latte", "latte_upscaled"), ("Pexels reals", "pexels", "pexels_as_gv")]
fig, ax = plt.subplots(figsize=(7.2, 3.6)); xx = np.arange(len(conds))
ax.bar(xx - .2, [100 * lp[a_]["flagged_fake"] for _, a_, _ in conds], .4, color=LBLUE, label="as recorded"); ax.bar(xx + .2, [100 * lp[b_]["flagged_fake"] for _, _, b_ in conds], .4, color=BLUE, label="encoding history swapped")
for i, (_, a_, b_) in enumerate(conds): ax.text(i - .2, 100 * lp[a_]["flagged_fake"] + 2, f"{100 * lp[a_]['flagged_fake']:.0f}", ha="center", fontsize=8); ax.text(i + .2, 100 * lp[b_]["flagged_fake"] + 2, f"{100 * lp[b_]['flagged_fake']:.0f}", ha="center", fontsize=8)
ax.set_xticks(xx); ax.set_xticklabels([c[0] for c in conds]); ax.set_ylim(0, 112); ax.set_ylabel("flagged as fake (%)"); ax.set_title("Does encoding history explain the errors? (150 clips per bar)")
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2); SAVE(fig, "g15_latte_probe.png")
figs.append(("g15_latte_probe.png", "Encoding history is not the cause", "Each pair re-encodes the same clips with another class's encoding history: reals and other fakes re-encoded like Latte (native 256 px, 8 fps), Latte upscaled to a real-like 640 px at 24 fps, Pexels re-encoded exactly like GenVideo reals.",
             "If the detector keyed on resampling or encoding, the paired bars would differ a lot. They barely move (and Latte gets harder, not easier), so both the Latte misses and the Pexels false alarms are about content."))

# ---------------------------------------------------------------- shared PDF helpers
st = dict(
    title=ParagraphStyle("t", fontName="NS-B", fontSize=25, leading=30, textColor=colors.HexColor(NAVY), spaceAfter=8), sub=ParagraphStyle("s", fontName="NS", fontSize=12.5, leading=17, textColor=colors.HexColor(GREY), spaceAfter=12),
    h1=ParagraphStyle("h1", fontName="NS-B", fontSize=14.5, leading=18, textColor=colors.HexColor(NAVY), spaceBefore=12, spaceAfter=6, keepWithNext=1),
    h2=ParagraphStyle("h2", fontName="NS-B", fontSize=11, leading=14, textColor=colors.HexColor(BLUE), spaceBefore=8, spaceAfter=3, keepWithNext=1),
    body=ParagraphStyle("b", fontName="NS", fontSize=9.4, leading=13.2, spaceAfter=5), note=ParagraphStyle("n", fontName="NS-I", fontSize=8.2, leading=11, textColor=colors.HexColor(GREY), spaceAfter=6),
    cell=ParagraphStyle("c", fontName="NS", fontSize=8.2, leading=10.6), head=ParagraphStyle("hd", fontName="NS-B", fontSize=8.2, leading=10.6, textColor=colors.white),
    bul=ParagraphStyle("bu", fontName="NS", fontSize=9.2, leading=12.6, leftIndent=13, bulletIndent=2, spaceAfter=3), ref=ParagraphStyle("r", fontName="NS", fontSize=8.8, leading=12, leftIndent=14, firstLineIndent=-14, spaceAfter=4.5),
    code=ParagraphStyle("co", fontName="NM", fontSize=7.4, leading=9.6, textColor=colors.HexColor(NAVY), backColor=colors.HexColor("#eef3f9"), borderPadding=4, spaceAfter=7))
P = lambda t, s="body": Paragraph(t, st[s]); LIGHT = colors.HexColor("#eef3f9"); NV = colors.HexColor(NAVY)


def table(rows, widths, sev_col=None):
    data = [[Paragraph(str(c), st["head"] if i == 0 else st["cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1)
    s = [("BACKGROUND", (0, 0), (-1, 0), NV), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), .25, colors.HexColor("#d5dbe3")), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 5)]
    s += [("BACKGROUND", (0, i), (-1, i), LIGHT) for i in range(2, len(rows), 2)]
    t.setStyle(TableStyle(s)); return t


def build(path, story, title, footer_text):
    def foot(c, d):
        c.saveState(); c.setFont("NS", 7.5); c.setFillColor(colors.HexColor(GREY)); c.drawString(18 * mm, 10 * mm, footer_text); c.drawRightString(192 * mm, 10 * mm, f"Page {d.page}")
        c.setStrokeColor(colors.HexColor("#d5dbe3")); c.line(18 * mm, 14 * mm, 192 * mm, 14 * mm); c.restoreState()
    SimpleDocTemplate(path, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=20 * mm, title=title, author="TBD").build(story, onFirstPage=lambda c, d: None, onLaterPages=foot); print("wrote", path)


def fimg(n, w=170):
    from PIL import Image as PI
    iw, ih = PI.open(FIG / n).size; return Image(str(FIG / n), width=w * mm, height=w * mm * ih / iw)


# ================================================================ 1. GRAPHS
s = [Spacer(1, 30 * mm), P("Graphs", "title"), P("Every chart behind the results of the agentic AI-generated-video detector, with what it shows and how to read it", "sub"),
     P(f"{len(figs)} charts, generated from the saved result files in runs/. 'First system' = CLIP final-layer tools on the first window; 'augmentation-only' adds multi-layer CLIP tools, a second "
       "window and recompression augmentation; 'deployed' also trains on new real sources and noise copies. Balanced accuracy is the mean of fake recall and real recall at a fixed 0.5 threshold.", "body"), PageBreak()]
for i, (f, t, shows, how) in enumerate(figs, 1):
    s += [KeepTogether([P(f"Figure {i}. {t}", "h1"), fimg(f), P(f"<b>What it shows.</b> {shows}", "body"), P(f"<b>How to read it.</b> {how}", "body")]), CondPageBreak(95 * mm)]
build("docs/Graphs.pdf", s, "Graphs: agentic detection of fully AI-generated video", "Graphs: agentic detection of fully AI-generated video")

# ================================================================ 2. LIMITATIONS
sev = lambda x: f"<b><font color='{ {'High': RED, 'Medium': AMBER, 'Low': GREEN}[x] }'>{x}</font></b>"
lat = v2["Latte"]["fusion_all"]
s = [Spacer(1, 26 * mm), P("Limitations of the System", "title"), P("What the results do and do not show, the evidence for each limit, how far it affects the claims, and what would address it", "sub"),
     P(f"This document is deliberately blunt. The headline results ({pre(LG['bal_acc'])} balanced accuracy on held-out generators) are real measurements, and every limit below constrains how they can be used or cited. "
       "Revised 9 November 2026 for the deployed model; the 1 November version's limit 'one real-video source' has now been tested, and it turned out to be the most serious one.", "body"),
     P("Summary", "h1"),
     table([["#", "Limitation", "Severity", "Effect on the claims"],
            ["1", "Real video from unfamiliar sources is often called fake", sev("High"), f"Up to 96% false positives on a source never trained on; {pre(R2['pexels'])} on Pexels even after training on part of it"],
            ["2", "Style and content bias", sev("High"), "Part of the separability is not generation artifacts; limit 1 is the consequence"],
            ["3", "The headline depends on the test protocol", sev("High"), f"{pre(LG['bal_acc'])} (15 held out singly) vs {pre(SP['bal_acc'])} (4 held out together); target met only in the first"],
            ["4", "Latte (low-resolution generator) is consistently weak", sev("Medium"), "Accounts for most of the stress-test shortfall; worse after adding new real sources"],
            ["5", "Recall drops under heavy compression", sev("Medium"), "About ten points of fake recall lost at H.264 CRF 35 and double compression"],
            ["6", "The LLM planner and retrieval add little", sev("Medium"), "Architecture is functional, but the benefit is not demonstrated"],
            ["7", "The VLM inspector failed validation", sev("Medium"), "Excluded from the verdict; its notes are not reliable evidence"],
            ["8", "Report guardrail checks form, not meaning", sev("Medium"), "Reports are faithful to numbers, but meaning is not checked"],
            ["9", "Statistical depth is limited in places", sev("Low"), "Single LOGO and leave-one-source-out runs; reused test reals; no per-generator intervals"],
            ["10", "Scope: video-level, full-synthesis only", sev("Low"), "No face swaps, partial edits, audio or adversarial testing"]], [8, 66, 18, 82]), PageBreak()]
s += [P("1. Data limitations", "h1"),
      P(f"<b>1.1 Real video from unfamiliar sources (High).</b> Trained on GenVideo reals only, the detector called {pre(r2a['pexels'])} of held-out Pexels stock clips, {pre(r2a['ssv2'])} of Something-Something v2 phone "
        f"clips and {pre(r2a['hmdb51'])} of HMDB51 clips fake. Training on half of each source brings the held-out rates to {pre(R2['pexels'])}, {pre(R2['ssv2'])} and {pre(R2['hmdb51'])} ({pre(R2['all'])} overall). "
        f"But a source left out of training stays nearly as bad as before: Pexels {pre(LSOO['Pexels']['pexels'])}, SSv2 {pre(LSOO['SSv2']['ssv2'])}, HMDB51 {pre(LSOO['HMDB51']['hmdb51'])}. "
        "Four real sources are not coverage of real-world footage, and any deployment on footage unlike them should expect a high false-alarm rate. "
        "<b>Remedy:</b> many more, deliberately different real sources, with leave-one-source-out reporting as a standard metric; per-domain threshold calibration."),
      P("<b>1.2 Deferred datasets (Medium).</b> GenVidBench, DeeperForensics-1.0 and FaceForensics++ were not used, so there is no face-swap control and no fresh-generator set."),
      P("<b>1.3 Short analysis window (Low).</b> Each video is scored on the first 2 s (16 frames at 8 fps) and, when long enough, a second 2 s window. Generated clips longer than about 4 s are not analysed beyond that.")]
s += [fimg("g14_real_sources.png", 150), P("Figure A. False positives on held-out real clips from three new sources (limitation 1.1).", "note"), PageBreak()]
s += [P("2. Evaluation limitations", "h1"),
      P(f"<b>2.1 The headline depends on the protocol (High).</b> Holding out one generator at a time gives {pre(LG['bal_acc'])} balanced accuracy (AUC {LG['auc']:.3f}). "
        f"Holding out Sora 2, Veo 3, Latte and Wan 2 together gives {pre(SP['bal_acc'])} (AUC {SP['auc']:.3f}). The 92% target is met only under the first protocol; quoting the first number without the protocol would overstate the result."),
      P(f"<b>2.2 Latte (Medium).</b> Leave-one-out balanced accuracy for Latte is {pre(lat['bal_acc'])} (fake recall {pre(lat['tpr'])}, AUC {lat['auc']:.3f}), and in the stress test only about half of its fakes are caught; "
        "it is 39% of the held-out fakes there. A re-encoding experiment rules out its resampling history as the cause (Figure B). Adding new real sources made Latte worse, probably because its short, "
        "low-motion 256-pixel clips resemble the new low-resolution real footage."),
      P("<b>2.3 Statistical depth (Low).</b> The 15-generator test and the leave-one-source-out runs are single runs (the stress test has 3 seeds, std at most 0.3 point). The same 1,159 GenVideo test reals and 1,254 new-source "
        "held-out reals are reused in every fold. Robustness uses 320 clips and the LLM-agent ablation 200. Retrieval is evaluated on 24 queries written by the authors alongside the knowledge base.")]
s += [fimg("g15_latte_probe.png", 140), P("Figure B. Swapping encoding histories barely moves the scores (limitation 2.2).", "note"), PageBreak()]
s += [P("3. Method limitations", "h1"),
      P("<b>3.1 Style and content bias (High).</b> Raw container metadata classifies the clips perfectly (AUC 1.000), so the pipeline normalises every clip. Even so, a classifier that sees only colour, sharpness and edge "
        "statistics of the normalised frames reaches AUC 0.797, and limit 1.1 shows the practical effect: the detector partly learns what its training reals look like."),
      P(f"<b>3.2 Compression robustness (Medium).</b> Ranking quality is stable (AUC 0.980 or above under all 12 perturbations, five of them unseen), but fake recall at the fixed 0.5 threshold falls to "
        f"{pre(rob3['h264_crf35']['tpr'])} at H.264 CRF 35 and {pre(rob3['double_comp']['tpr'])} under double compression (clean {pre(rob3['clean']['tpr'])}). Before augmentation these were 46% and 52%."),
      P(f"<b>3.3 The agent adds little (Medium).</b> The LLM planner reaches the same accuracy as a hand-written rule policy ({pre(abl_llm['full_agent']['bal_acc'])} vs {pre(abl_llm['scripted_agent']['bal_acc'])} on the 200-clip subset) "
        f"at about {abl_llm['full_agent']['wall_s_per_video'] / abl_llm['scripted_agent']['wall_s_per_video']:.0f}× the time. The agent saves tool calls ({abl['scripted_agent']['mean_calls']:.1f} vs {abl['tools_only_2win']['mean_calls']:.1f}) "
        "but does not improve accuracy: the remaining errors are fakes that every tool scores as real, which escalation cannot fix."),
      P(f"<b>3.4 Retrieval and case memory add nothing measurable (Medium).</b> Adding case memory to the fusion changes balanced accuracy by {100 * abs(abl['+rag']['bal_acc'] - abl['tools_only_2win']['bal_acc']):.1f} point. The knowledge base is hand-written, and its evaluation is saturated."),
      P("<b>3.5 The VLM inspector failed validation (Medium).</b> On 30 clips (15 real, 15 fake) its anomaly score gives AUC 0.07, inverted: it flagged all 15 real clips and only 3 of 15 fakes. "
        "It never enters the fused probability and is off by default. The test was run on CPU before the GPU build and was not repeated."),
      P("<b>3.6 Weak tools (Low).</b> The optical-flow and frequency tools alone reach AUC 0.75 and 0.67 and have high false-positive rates.")]
s += [fimg("g13_vlm.png", 105), P("Figure C. The VLM inspector scores real clips higher than generated ones (limitation 3.5).", "note"), PageBreak()]
s += [P("4. Report-generation limitations", "h1"),
      P(f"<b>4.1 The guardrail checks form, not meaning (Medium).</b> On {rep2['videos']} videos the report writer produced {rep2['raw']} claims. {rep2['dropped_invalid_citation']} had an invalid citation and {rep2['dropped_number']} a number "
        f"that did not match the evidence; {rep2['dropped_overgeneralisation']} ({pre(rep2['dropped_overgeneralisation'] / rep2['raw'])}) were over-generalisations such as 'all frames' when only three were listed, which numeric checks cannot see. "
        "The reports restate tool scores with little interpretation."),
      P("<b>4.2 Semantic faithfulness is unmeasured (Medium).</b> A keyword heuristic for direction errors (calling a low score high) gave mostly false positives and was discarded. There is no automatic measure of whether a report's reasoning is right."),
      P("5. Scope limitations", "h1"),
      *[Paragraph(t, st["bul"], bulletText="•") for t in [
          "The system estimates the likelihood that a video is <b>fully AI-generated</b>. It does not detect face swaps, partial edits or re-timed real footage, and a low probability is <b>not proof of authenticity</b>.",
          "Not tested: adversarial attacks, audio, performance on native (un-normalised) files, and generators released after the data was collected.",
          "Behaviour on videos with very different framing (vertical video, heavy letterboxing, very low resolution) was not studied.",
          "The system is research software and should not be the sole basis for consequential decisions about people or content; limit 1.1 shows it can call large fractions of ordinary footage fake."]],
      P("6. Engineering limitations", "h1"),
      *[Paragraph(t, st["bul"], bulletText="•") for t in [
          "Heavy jobs must be run one at a time: training peaks at about 9 GB of RAM, and two at once exhausted 15 GB on the development machine.",
          "Local models run through a CUDA build of llama.cpp created in user space (no root); this is not a packaged, portable installation.",
          "Unit tests cover normalisation, metrics, the guardrail, the agent control flow and the splits; the trained models themselves and the LLM prompts are not unit tested.",
          "Author names and the code licence are not yet set."]],
      P("7. What would reduce these limits, in order of value", "h1"),
      table([["Step", "Addresses"], ["Add many more, deliberately different real sources; report leave-one-source-out false-positive rates", "1, 2"], ["Calibrate the threshold per deployment domain on a small labelled sample", "1"],
             ["Collect more short, low-resolution, low-motion fakes (Latte-like)", "4"], ["Repeat LOGO and leave-one-source-out with several seeds; add per-generator intervals", "9"],
             ["Replace the LLM planner with the rule policy, or give it a decision it can influence (e.g. flag out-of-distribution footage)", "6"], ["Add a semantic faithfulness check for reports", "8"], ["Drop the VLM from claims unless a larger model validates", "7"]], [140, 34])]
build("docs/Limitations.pdf", s, "Limitations of the agentic AI-generated-video detector", "Limitations of the system")

# ================================================================ 3. REFERENCES AND DATA
s = [Spacer(1, 26 * mm), P("References and Data Used", "title"), P("Datasets, pretrained models, software, hardware and the literature behind the system", "sub"),
     P("Everything the experiments consumed or built on, with the exact amounts used. Licences are stated as recorded on each source page where known; they were not independently verified and should be checked before redistribution or commercial use.", "body"),
     P("1. Datasets used", "h1"),
     table([["Dataset", "Source", "Clips used", "Role"],
            ["GenVideo (10 shards of a community mirror of the 50k set)", "Hugging Face: sshaiton/GenVideo-50k-shard (shards 0 to 9); per-clip JSON labels; card lists the MIT licence", "12,015 (6,053 real, 5,962 fake; 10 generators)", "Train / val / test"],
            ["Sora 2 clips", "Hugging Face: 34data/gen-videos-sora2", "302 fake", "Held-out generator"], ["Veo 3 clips", "Hugging Face: 34data/gen-videos-veo3", "314 fake", "Held-out generator"],
            ["Kling clips", "Hugging Face: 34data/gen-videos-kling", "300 fake", "Held-out generator"], ["Wan 2 clips", "Hugging Face: 34data/gen-videos-wan2", "300 fake", "Held-out generator"],
            ["HunyuanVideo clips", "Hugging Face: 34data/gen-videos-hunyuanvideo", "1,517 fake", "Held-out generator"],
            ["Pexels stock footage", "Hugging Face: zengxianyu/open-sora-pexels-subset (Pexels licence)", "575 real", "New real source: 317 train / 258 held out"],
            ["HMDB51", "Hugging Face: divm/hmdb51 (check the original Serre-lab release for licence terms)", "1,000 real", "New real source: 498 train / 502 held out"],
            ["Something-Something v2 (240p)", "Hugging Face: jayzhu486/Something_Something_V2_240p (mirror card says Apache-2.0; the original dataset licence is research-only)", "1,000 real (random sample of one shard)", "New real source: 506 train / 494 held out"],
            ["<b>Total</b>", "", f"<b>{len(man):,}</b>", ""]], [46, 62, 36, 30]),
     P("Not used (deferred): GenVidBench (Hugging Face jian-0/GenVidBench, about 216 GB), DeeperForensics-1.0 (research licence on request), FaceForensics++ (access request). The video files are not redistributed with this project.", "note"),
     P("2. Clips per source and split", "h1")]
grp_s = pd.Series(grp, name="g"); tb = pd.crosstab(grp_s, man.split); tb["total"] = tb.sum(1)
cols = [c for c in ("train", "val", "test", "test2", "unseen_test") if c in tb]
rows = [["Source", *[{"unseen_test": "held out entirely", "test2": "test2 (held out)"}.get(c, c) for c in cols], "total"]] + [[g, *[int(r[c]) for c in cols], int(r["total"])] for g, r in tb.sort_values("total", ascending=False).iterrows()]
s += [table(rows, [42, 20, 18, 18, 26, 28, 20]), P("Splits use seed 1337: GenVideo clips are split 70/10/20 per generator, except Pika and Latte (and all five modern generators), which are held out entirely. New-source reals are split train / test2 by an MD5 hash of the path; test2 is never trained on.", "note"), PageBreak()]
s += [P("3. Native video formats (why normalisation was needed)", "h1"),
      table([["Source", "Native resolution", "Frame rate", "Typical duration"], ["Real (GenVideo)", "mostly 640×360", "24 fps", "about 10 s"], ["GenVideo fakes (various)", "256 to 1,024 px wide", "mostly 7 to 10 fps", "about 4 s"],
             ["Latte", "256×256", "8 fps", "2 s"], ["Sora 2", "1280×704", "30 fps", "about 15 s"], ["Veo 3", "1280×720", "24 fps", "8 s"], ["Kling", "1440×1440", "24 fps", "about 10 s"],
             ["Wan 2", "1280×720", "30 fps", "about 15 s"], ["HunyuanVideo", "848×480", "10 fps", "about 15 s"], ["Pexels (real)", "mostly 1920×1080, landscape or portrait", "24 to 30 fps", "median 12 s (3 to 59 s)"],
             ["HMDB51 (real)", "320 to 432 × 240", "30 fps", "median 2.6 s (1 to 11 s)"], ["Something-Something v2 (real)", "320 to 428 × 240", "12 fps", "median 3.8 s (1 to 6 s)"]], [52, 50, 38, 34]),
      P("Measured with ffprobe on samples of each source (40 clips per new real source). Raw metadata alone classifies real versus fake perfectly (AUC 1.000), so every clip is normalised: 16 frames at 8 fps, centre square crop, area resize to 256 px, common JPEG round trip.", "note"),
      P("4. Pretrained models and software", "h1"),
      table([["Component", "Model / library", "Version or source"],
             ["Frame embeddings", "CLIP ViT-L/14 (OpenAI weights) via open_clip", "open_clip_torch 3.3.0"], ["Second backbone (evaluated, dropped)", "DINOv2 ViT-B/14 (lvd142m) via timm", "timm 1.0.30"],
             ["Agent and report LLM", "Qwen3-4B-Instruct-2507, Q4_K_M GGUF", "Hugging Face: unsloth/Qwen3-4B-Instruct-2507-GGUF"], ["Vision-language inspector", "Qwen2.5-VL-3B-Instruct Q4_K_M + mmproj-F16", "Hugging Face: unsloth/Qwen2.5-VL-3B-Instruct-GGUF"],
             ["LLM runtime", "llama.cpp via llama-cpp-python, CUDA build", "llama_cpp_python 0.3.36; CUDA 13.4 toolkit"], ["Text embeddings", "bge-small-en-v1.5 via sentence-transformers", "sentence-transformers 6.2.0"],
             ["Vector store, keyword search", "Qdrant (embedded), BM25", "qdrant-client 1.20.0; rank-bm25 0.2.2"], ["Agent orchestration", "LangGraph", "langgraph 1.2.18"],
             ["Tool models", "LightGBM, scikit-learn, PyTorch", "lightgbm 4.7.0; scikit-learn 1.9.1; torch 2.14.1 (CUDA 13)"], ["Video processing", "FFmpeg (libx264, libx265, libvpx-vp9, SVT-AV1)", "system package"],
             ["Other", "OpenCV, NumPy, pandas, Gradio, ReportLab, Matplotlib", "5.0.0; 2.5.4; 2.3.3; 6.31.0; 5.1.0; 3.11.2"]], [44, 70, 60]),
      P("5. Hardware and settings", "h1"),
      *[Paragraph(t, st["bul"], bulletText="•") for t in ["NVIDIA GeForce RTX 3060 Laptop GPU (6 GB), 15 GB RAM, 12 CPU threads, Linux; Python 3.14.",
                                                         "Seeds: manifest 1337; ablation and robustness samples 7; Latte probe 11; training seeds 0, 1, 2 (stress test); LLMs run greedy (temperature 0, seed 0).",
                                                         "Fixed decision threshold of 0.5 everywhere; fusion calibrated on out-of-fold, generator-held-out scores; nothing tuned on held-out data."]], PageBreak()]
refs = [
    "A. Radford, J. W. Kim, C. Hallacy, et al. <i>Learning Transferable Visual Models From Natural Language Supervision</i> (CLIP). ICML 2021.",
    "U. Ojha, Y. Li, Y. J. Lee. <i>Towards Universal Fake Image Detectors that Generalize Across Generative Models</i> (UnivFD). CVPR 2023.",
    "H. Chen, et al. <i>DeMamba: AI-Generated Video Detection on Million-Scale GenVideo Benchmark.</i> arXiv 2024.",
    "Z. Ni, et al. <i>GenVidBench: A Challenging Benchmark for Detecting AI-Generated Video.</i> 2025.",
    "J. Bai, et al. <i>AI-Generated Video Detection via Spatio-Temporal Anomaly Learning</i> (AIGVDet). PRCV 2024.",
    "M. Oquab, T. Darcet, T. Moutakanni, et al. <i>DINOv2: Learning Robust Visual Features without Supervision.</i> 2023. (evaluated, not used in the final system)",
    "H. Kuehne, H. Jhuang, E. Garrote, T. Poggio, T. Serre. <i>HMDB: A Large Video Database for Human Motion Recognition.</i> ICCV 2011.",
    "R. Goyal, et al. <i>The \"Something Something\" Video Database for Learning and Evaluating Visual Common Sense.</i> ICCV 2017.",
    "L. Jiang, R. Li, W. Wu, C. Qian, C. C. Loy. <i>DeeperForensics-1.0: A Large-Scale Dataset for Real-World Face Forgery Detection.</i> CVPR 2020. (deferred dataset)",
    "A. Rössler, D. Cozzolino, L. Verdoliva, C. Riess, J. Thies, M. Nießner. <i>FaceForensics++: Learning to Detect Manipulated Facial Images.</i> ICCV 2019. (deferred dataset)",
    "G. Ke, Q. Meng, T. Finley, et al. <i>LightGBM: A Highly Efficient Gradient Boosting Decision Tree.</i> NeurIPS 2017.",
    "A. Yang, et al. <i>Qwen3 Technical Report.</i> 2025. &nbsp; S. Bai, et al. <i>Qwen2.5-VL Technical Report.</i> 2025.",
    "S. Xiao, Z. Liu, P. Zhang, N. Muennighoff. <i>C-Pack: Packaged Resources To Advance General Chinese Embedding</i> (BGE). 2023.",
    "S. Robertson, H. Zaragoza. <i>The Probabilistic Relevance Framework: BM25 and Beyond.</i> Foundations and Trends in Information Retrieval, 2009.",
    "J. Platt. <i>Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods.</i> 1999. (Platt scaling)",
    "G. Farnebäck. <i>Two-Frame Motion Estimation Based on Polynomial Expansion.</i> SCIA 2003. (optical flow used by the temporal tool)",
    "G. Gerganov and contributors. <i>llama.cpp</i>, https://github.com/ggml-org/llama.cpp. &nbsp; LangChain. <i>LangGraph</i>, https://github.com/langchain-ai/langgraph. &nbsp; Qdrant. <i>qdrant-client</i>.",
    "Coalition for Content Provenance and Authenticity. <i>C2PA Technical Specification.</i> (provenance design reference; not implemented in the evaluated system)"]
s += [P("6. References", "h1"), *[Paragraph(f"[{i}] {r}", st["ref"]) for i, r in enumerate(refs, 1)],
      P("Citations are given as authors, title, venue and year; check each against the original publication before use in a manuscript.", "note"),
      P("7. Files in this project", "h1"),
      table([["What", "Where"], ["Code", "deepfake/, scripts/, tests/ (git repository)"], ["Manifest and splits", "data/manifest/synthetic.csv (GenVideo + generators from python -m deepfake.data.synth_manifest; new real sources appended by scripts/extract_real2.py)"],
             ["Trained system", "models/system2.joblib (deployed); system2_aug / system2_real2 / system2_noaug (comparisons); models/system.joblib (first system)"],
             ["Raw results and logs", "runs/*.json, runs/*.csv, runs/logs/"], ["Documents", "README.md, docs/FINAL_REPORT.md, docs/paper.md, docs/*.pdf"], ["Knowledge base", "docs/kb/chunks.md (25 chunks)"]], [44, 130])]
build("docs/References_and_Data.pdf", s, "References and data used", "References and data used")
