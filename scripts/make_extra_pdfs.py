"""Three PDFs from the measured results: docs/Graphs.pdf, docs/Limitations.pdf, docs/References_and_Data.pdf (+ docs/figures/g*.png).
All numbers come from runs/ via scripts/results_final.py (deployed model v1.0 = recompression + noise augmentation + eight real sources
+ ModelScope); references come from docs/references.bib via scripts/bibtools.py."""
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
from scripts.bibtools import bib_entries, fmt_ref

FD = Path("/usr/share/fonts/noto")
for name, f in (("NS", "NotoSans-Regular"), ("NS-B", "NotoSans-Bold"), ("NS-I", "NotoSans-Italic"), ("NS-BI", "NotoSans-BoldItalic"), ("NM", "NotoSansMono-Regular")):
    pdfmetrics.registerFont(TTFont(name, str(FD / f"{f}.ttf")))
pdfmetrics.registerFontFamily("NS", normal="NS", bold="NS-B", italic="NS-I", boldItalic="NS-BI")

FIG = Path("docs/figures"); FIG.mkdir(parents=True, exist_ok=True)
abl_cpu = J("ablation_llm.json"); sysev = E
man = pd.read_csv("data/manifest/synthetic.csv")
BLUE, LBLUE, RED, GREEN, GREY, NAVY, AMBER = "#2f5f9e", "#9db4d1", "#b03a2e", "#1e7a4f", "#5b6573", "#1b2a41", "#b9770e"
ORD = ("#86b6ef", "#3987e5", "#104281")                          # ordinal blue ramp (older / weaker -> newer / deployed), validated
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10.5, "axes.titleweight": "bold"})
GENS = sorted(v2, key=lambda g: v2[g]["fusion_all"]["bal_acc"])
mac = lambda k, q: macro(v2, k)[q]
SAVE = lambda fig, n: (fig.tight_layout(), fig.savefig(FIG / n, dpi=170), plt.close(fig))
pre = lambda x: f"{100 * x:.1f}%"
NM8 = [k for k in SRC8 if k != "all"]; diag = {k: LSOO[NAMES[k]][k] for k in NM8}
figs = []                                                         # (file, title, shows, how-to-read)

# ---------------------------------------------------------------- charts
fig, ax = plt.subplots(figsize=(7.2, 5.2)); y = np.arange(len(GENS))
ax.barh([i + .27 for i, g in enumerate(GENS) if g in v1], [100 * v1[g]["fusion"]["bal_acc"] for g in GENS if g in v1], .27, color=ORD[0], label="first system")
ax.barh([i for i, g in enumerate(GENS) if g in va], [100 * va[g]["fusion_all"]["bal_acc"] for g in GENS if g in va], .27, color=ORD[1], label="augmentation-only")
ax.barh(y - .27, [100 * v2[g]["fusion_all"]["bal_acc"] for g in GENS], .27, color=ORD[2], label="deployed (3 seeds)",
        xerr=[[100 * (v2[g]["fusion_all"]["bal_acc"] - CI["generators"][g]["bal_acc_ci95"][0]) for g in GENS],
              [100 * (CI["generators"][g]["bal_acc_ci95"][1] - v2[g]["fusion_all"]["bal_acc"]) for g in GENS]], error_kw=dict(lw=.7, capsize=1.5))
ax.axvline(92, color=GREY, ls="--", lw=1, label="92% target"); ax.set_yticks(y); ax.set_yticklabels(GENS); ax.set_xlim(60, 100); ax.set_xlabel("balanced accuracy at threshold 0.5 (%)")
ax.set_title("Leave-one-generator-out: each generator held out"); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=4, frameon=False, fontsize=8); SAVE(fig, "g01_logo_balacc.png")
figs.append(("g01_logo_balacc.png", "Accuracy on each unseen generator", "Fusion balanced accuracy when one generator is held out of training and used only for testing: first system, augmentation-only model (both 15 generators, one seed), and the deployed model (16 generators, 3 seeds, 95% bootstrap intervals).",
             f"Bars to the right are better; the dashed line is the 92% target. Latte is the one generator well below it ({pre(v2['Latte']['fusion_all']['bal_acc'])}); ModelScope has no earlier bars because it was added for the final model."))

fig, ax = plt.subplots(figsize=(7.2, 4.4)); x = np.arange(len(GENS)); g = [v2[k]["fusion_all"] for k in GENS]
ax.bar(x - .2, [100 * a["tpr"] for a in g], .4, color=BLUE, label="fake recall (fakes caught)"); ax.bar(x + .2, [100 * a["tnr"] for a in g], .4, color=GREEN, label="real recall (GenVideo reals passed)")
ax.set_xticks(x); ax.set_xticklabels(GENS, rotation=55, ha="right"); ax.set_ylim(30, 101); ax.set_ylabel("%"); ax.set_title("Fake recall and real recall per held-out generator (deployed)")
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.42), ncol=2, frameon=False); SAVE(fig, "g02_recall_split.png")
figs.append(("g02_recall_split.png", "Two kinds of correct", "Fake recall (share of generated videos flagged) and real recall (share of GenVideo real videos passed), per held-out generator, 3-seed means.",
             f"Real recall is about 98 to 99% everywhere. The lowest bars are fake recall for Latte ({pre(v2['Latte']['fusion_all']['tpr'])}) and cog ({pre(v2['cog']['fusion_all']['tpr'])})."))

tools = ["clip_univfd", "synth_video", "temporal_head", "ml_univfd", "ml_head", "temporal", "frequency", "fusion_all"]
lab = {"fusion_all": "FUSION", "clip_univfd": "clip_univfd", "synth_video": "synth_video", "temporal_head": "temporal_head", "ml_univfd": "ml_univfd", "ml_head": "ml_head", "temporal": "temporal (flow)", "frequency": "frequency"}
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.8), sharey=True); yy = np.arange(len(tools))[::-1]
a.barh(yy, [100 * mac(t, "bal_acc") for t in tools], color=[NAVY if t == "fusion_all" else LBLUE for t in tools]); a.set_xlim(55, 100); a.set_title("Balanced accuracy (%)"); a.set_yticks(yy); a.set_yticklabels([lab[t] for t in tools])
b.barh(yy, [mac(t, "auc") for t in tools], color=[NAVY if t == "fusion_all" else LBLUE for t in tools]); b.set_xlim(.6, 1.0); b.set_title("AUC")
for ax_, vals, fmt in ((a, [100 * mac(t, "bal_acc") for t in tools], "{:.1f}"), (b, [mac(t, "auc") for t in tools], "{:.3f}")):
    for yi, v in zip(yy, vals): ax_.text(v, yi, " " + fmt.format(v), va="center", fontsize=8)
fig.suptitle("Every tool and the fusion, averaged over 16 held-out generators (3 seeds)", fontsize=10.5, fontweight="bold"); SAVE(fig, "g03_tools.png")
figs.append(("g03_tools.png", "Tools versus fusion", "Macro-average balanced accuracy and AUC of each tool and of the fused verdict across the 16 leave-one-generator-out runs (deployed recipe, 3-seed means).", "Fusion (dark) is highest on both measures. The flow and frequency tools are weak alone; the CLIP-based tools carry the result."))

fig, ax = plt.subplots(figsize=(7.2, 3.8)); ks = ["synth_video", "clip_univfd", "temporal_head", "ml_univfd", "ml_head", "fusion_all"]
seeds = [s for s in sysev if s.isdigit()]; m = [100 * np.mean([sysev[s][k]["bal_acc"] for s in seeds]) for k in ks]; sd = [100 * np.std([sysev[s][k]["bal_acc"] for s in seeds]) for k in ks]
ax.bar(range(len(ks)), m, yerr=sd, color=[NAVY if k == "fusion_all" else LBLUE for k in ks], capsize=3); ax.set_xticks(range(len(ks))); ax.set_xticklabels([lab[k] for k in ks], rotation=20, ha="right")
ax.set_ylim(75, 95); ax.axhline(92, color=GREY, ls="--", lw=1); ax.set_ylabel("balanced accuracy (%)"); ax.set_title("Stress test: Sora 2, Veo 3, Latte and Wan 2 removed together (3 seeds)")
for i, v in enumerate(m): ax.text(i, v + .6, f"{v:.1f}", ha="center", fontsize=8)
SAVE(fig, "g04_system_split.png")
figs.append(("g04_system_split.png", "The harder four-generator test", "Balanced accuracy of each tool and the fusion when four generators are withheld at the same time; error bars are the spread over 3 training seeds.", "The fusion (dark) is the best bar but sits below the 92% dashed line on this test."))

z0 = np.load("runs/system2_scores_final_seed0.npz"); yh = man.label.values[z0["held"]]; S = z0["S_fusion_all"]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.6), gridspec_kw={"width_ratios": [1, 1.2]})
a.hist(S[yh == 0], bins=25, range=(0, 1), color=GREEN, alpha=.75, label="real"); a.hist(S[yh == 1], bins=25, range=(0, 1), color=BLUE, alpha=.65, label="generated"); a.axvline(.5, color=GREY, ls="--", lw=1)
a.set_yscale("log"); a.set_xlabel("fused probability of full AI generation"); a.set_ylabel("videos (log scale)"); a.set_title("Score distributions (seed 0)"); a.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.25), ncol=2)
gg = ["Veo3", "Wan2", "Sora2", "Latte"]; rec = [100 * PER_GEN[k] for k in gg]
b.bar(gg, rec, color=[RED if k == "Latte" else BLUE for k in gg]); [b.text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=8.5) for i, v in enumerate(rec)]; b.set_ylim(0, 112); b.set_ylabel("fake recall at 0.5 (%)"); b.set_title("Held-out generators (3 seeds)")
SAVE(fig, "g05_scores_latte.png")
figs.append(("g05_scores_latte.png", "Score distributions and the Latte gap", "Left: fused probabilities for held-out GenVideo real and generated videos (log scale, seed 0). Right: share of each held-out generator's fakes above the 0.5 threshold (3-seed mean).", f"Real videos pile up near 0 and fakes near 1. Latte's fakes spread across the whole range, which is why only {pre(PER_GEN['Latte'])} are caught."))

fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.6)); ck = ["best_single", "tools_only", "tools_only_2win", "+rag", "scripted_agent"]
cl = ["best single\ntool", "all tools", "all tools\n+2 windows", "+ memory\n+ retrieval", "scripted\nagent"]; lo = [abl[k]["auc"] - abl[k]["auc_ci"][0] for k in ck]; hi = [abl[k]["auc_ci"][1] - abl[k]["auc"] for k in ck]
a.errorbar(range(5), [abl[k]["auc"] for k in ck], yerr=[lo, hi], fmt="o", color=BLUE, capsize=4); a.set_xticks(range(5)); a.set_xticklabels(cl, fontsize=7.5); a.set_ylim(.955, .992); a.set_ylabel("AUC with 95% interval"); a.set_title("Accuracy")
b.bar(range(5), [abl[k]["mean_calls"] for k in ck], color=LBLUE); [b.text(i, abl[k]["mean_calls"] + .15, f"{abl[k]['mean_calls']:.1f}", ha="center", fontsize=8.5) for i, k in enumerate(ck)]
b.set_xticks(range(5)); b.set_xticklabels(cl, fontsize=7.5); b.set_ylabel("tool calls per video"); b.set_title("Cost"); SAVE(fig, "g06_ablation.png")
figs.append(("g06_ablation.png", "What the agent and extra layers add", "Left: AUC with 95% intervals for each configuration on the 2,671-clip held-out split (deployed model). Right: average tool calls per video.",
             "Every fused configuration beats the best single tool with non-overlapping intervals; case memory and retrieval add nothing; the scripted agent gets close to running everything with less than half the calls."))

fig, ax = plt.subplots(figsize=(6.4, 3.4)); nm = ["scripted agent", "LLM agent\n(CPU, first run)", "LLM agent\n(GPU)"]; vals = [abl_llm["scripted_agent"]["wall_s_per_video"], abl_cpu["full_agent"]["wall_s_per_video"], abl_llm["full_agent"]["wall_s_per_video"]]
ax.bar(nm, vals, color=[LBLUE, LBLUE, BLUE]); [ax.text(i, v + .15, f"{v:.2f} s", ha="center") for i, v in enumerate(vals)]; ax.set_ylabel("seconds per video"); ax.set_title("Agent speed per video"); SAVE(fig, "g07_speed.png")
figs.append(("g07_speed.png", "Speed of the agent", "Seconds per video for the rule-based agent, the LLM agent on CPU (first run) and on the GPU after the CUDA rebuild.", f"The GPU build is about {vals[1] / vals[2]:.1f} times faster than the CPU run; the rule-based agent needs no LLM at all and is as accurate."))

rn = list(rob); fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.4), sharex=True)
for ax_, key, t in zip(axes, ("auc", "tpr", "tnr"), ("AUC", "fake recall at 0.5", "real recall at 0.5")):
    for i, n in enumerate(rn):
        if rob[n].get("unseen"): ax_.axvspan(i - .4, i + .4, color="#efefec", lw=0, zorder=0)
    ax_.plot([i for i, n in enumerate(rn) if n in rob1], [rob1[n][key] for n in rn if n in rob1], "o--", color=ORD[0], ms=3.5, label="first system (n=100)")
    ax_.plot(range(len(rn)), [rob_v1[n][key] for n in rn], "o-", color=ORD[1], ms=3.5, label="v1 (n=320)")
    ax_.plot(range(len(rn)), [rob[n][key] for n in rn], "o-", color=ORD[2], ms=3.5, label="deployed (n=320)")
    ax_.set_xticks(range(len(rn))); ax_.set_xticklabels(rn, rotation=60, ha="right", rotation_mode="anchor", fontsize=6.5); ax_.set_title(t); ax_.set_ylim(.9 if key == "auc" else .4, 1.0 if key == "auc" else 1.02)
axes[0].legend(frameon=False, fontsize=6.5, loc="lower left"); fig.suptitle("Robustness (160 fake + 160 real, same clips for v1 and deployed; shaded = no augmentation covers it)", fontsize=9, fontweight="bold"); SAVE(fig, "g08_robustness.png")
figs.append(("g08_robustness.png", "Robustness to degradation", "AUC, fake recall and real recall after each of 12 perturbations; shaded perturbations are not covered by any augmentation family.",
             f"AUC (left) stays at {min(v['auc'] for v in rob.values()):.3f} or above everywhere. Fake recall at the fixed threshold (middle) is lowest under heavy H.264 ({pre(rob['h264_crf35']['tpr'])}), far above the first system. v1 and the deployed model are within noise of each other."))

fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.4)); nm = ["raw file\nmetadata", "appearance of\nnormalised frames", "our detector\n(deployed)"]
au = [sc["meta"]["logo_macro_auc"], sc["lowlevel"]["logo_macro_auc"], LG["auc"]]; ba = [100 * sc["meta"]["logo_macro_bal_acc"], 100 * sc["lowlevel"]["logo_macro_bal_acc"], 100 * LG["bal_acc"]]
a.bar(nm, au, color=[RED, LBLUE, BLUE]); a.set_ylim(.5, 1.03); a.set_title("AUC"); [a.text(i, v + .01, f"{v:.3f}", ha="center") for i, v in enumerate(au)]
b.bar(nm, ba, color=[RED, LBLUE, BLUE]); b.set_ylim(50, 105); b.set_title("Balanced accuracy (%)"); [b.text(i, v + 1, f"{v:.1f}", ha="center") for i, v in enumerate(ba)]
for ax_ in (a, b): ax_.tick_params(axis="x", labelsize=8)
fig.suptitle("Shortcut checks: how much can be learned without looking for generation artifacts?", fontsize=10, fontweight="bold"); SAVE(fig, "g09_shortcuts.png")
figs.append(("g09_shortcuts.png", "Shortcut baselines", "Classifiers that see only raw container metadata, or only simple colour/sharpness/edge statistics of the normalised frames, under the same 16-generator held-out protocol.",
             f"Raw metadata ranks every fake above every real (AUC {sc['meta']['logo_macro_auc']:.3f}), which is why every result uses the normalised pipeline. Appearance alone reaches AUC {sc['lowlevel']['logo_macro_auc']:.2f}; the detector is well above both."))

fig, ax = plt.subplots(figsize=(7.2, 3.6)); ece = [mac(t, "ece") for t in tools]; ax.bar(range(len(tools)), ece, color=[NAVY if t == "fusion_all" else LBLUE for t in tools])
ax.set_xticks(range(len(tools))); ax.set_xticklabels([lab[t] for t in tools], rotation=25, ha="right"); ax.set_ylabel("expected calibration error (lower is better)"); ax.set_title("Calibration of each tool and of the fusion")
[ax.text(i, v + .004, f"{v:.3f}", ha="center", fontsize=8) for i, v in enumerate(ece)]; SAVE(fig, "g10_calibration.png")
figs.append(("g10_calibration.png", "Calibration", "Expected calibration error (15 bins) for each tool and the fused verdict, averaged over the 16 held-out generators.", "The multi-layer head and the fusion have among the lowest errors; the flow and frequency tools are poorly calibrated."))

RN = {"genvideo": "GenVideo", "pexels": "Pexels", "mixkit": "Mixkit", "davis": "DAVIS", "ssv2": "SSv2", "dashcam": "dashcam", "hmdb51": "HMDB51", "charades": "Charades", "epic": "EPIC-KITCHENS"}
grp = np.where(man.label == 0, "real: " + man.source_dataset.map(RN).fillna(man.source_dataset), man.generator)
cnts = pd.Series(grp).value_counts().sort_values(); order = list(cnts.index)
def role(g):
    sp = man.split.values[grp == g]
    return "real" if g.startswith("real") else "external test only" if (sp == "ext_test").all() else "seen in training" if (sp == "train").any() else "held out entirely"
roles = {g: role(g) for g in order}
fig, ax = plt.subplots(figsize=(7.2, 6.4)); cmap = {"real": GREEN, "seen in training": BLUE, "held out entirely": RED, "external test only": AMBER}
ax.barh(order, cnts.values, color=[cmap[roles[g]] for g in order]); ax.set_xlabel("clips"); ax.set_title(f"Dataset composition ({len(man):,} clips)"); ax.tick_params(axis="y", labelsize=7.5)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in cmap.values()], labels=list(cmap), frameon=False, loc="lower right"); SAVE(fig, "g11_data.png")
n_real = int((man.label == 0).sum())
figs.append(("g11_data.png", "What the data looks like", "Number of clips per source: real videos (GenVideo and eight new sources), generators in training splits, generators held out entirely, and GenVidBench fakes used only as an external test (ModelScope is split between training and external test).",
             f"Real clips (green) are {n_real:,} of {len(man):,}; 4,393 come from the eight new sources, about half of each held out as 'test2'. Red and amber bars are generators the deployed model was never trained on."))

fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.5)); xx = np.arange(2)
a.bar(xx - .2, [rep["raw"], rep3["raw"]], .4, color=LBLUE, label="written"); a.bar(xx + .2, [rep["kept"], rep3["kept"]], .4, color=BLUE, label="kept by the guardrail")
a.set_xticks(xx); a.set_xticklabels(["sample 1", "sample 2 (held out)"]); a.set_title("Report claims (30 videos each)"); a.legend(frameon=False, fontsize=8, loc="lower center")
mm_ = ["dense", "bm25", "hybrid"]; xx = np.arange(3); b.bar(xx, [RETU[m_]["precision@3"] for m_ in mm_], .55, color=[LBLUE, BLUE, LBLUE])
[b.text(i, RETU[m_]["precision@3"] + .02, f"{RETU[m_]['precision@3']:.2f}", ha="center") for i, m_ in enumerate(mm_)]
b.set_xticks(xx); b.set_xticklabels(mm_); b.set_ylim(0, 1.12); b.set_title(f"Retrieval precision@3 on the agent's\n{RETU['distinct_queries']} real queries"); SAVE(fig, "g12_reports_retrieval.png")
figs.append(("g12_reports_retrieval.png", "Reports and retrieval", "Left: claims the report writer produced and kept on two disjoint samples of 30 videos. Right: precision of the top three retrieved knowledge-base chunks for the queries the agent actually issues.",
             f"No claim had an invalid citation or a wrong number; removed claims were over-generalisations, misbound values or verdict wording. Hand labels show {faith3['new']['kept_unfaithful']} of {faith3['new']['kept']} kept claims in the held-out sample are still wrong in meaning. Keyword search (BM25) is the most precise retriever, so it is the default."))

fig, ax = plt.subplots(figsize=(5.6, 3.5)); rows = vlm["rows"]; sc_f = [r["score"] for r in rows if r["label"] == 1]; sc_r = [r["score"] for r in rows if r["label"] == 0]
ax.bar(["generated\n(15 clips)", "real\n(15 clips)"], [np.mean(sc_f), np.mean(sc_r)], color=[BLUE, GREEN]); [ax.text(i, v + .02, f"{v:.2f}", ha="center") for i, v in enumerate([np.mean(sc_f), np.mean(sc_r)])]
ax.set_ylim(0, 1.15); ax.set_ylabel("mean VLM anomaly score"); ax.set_title(f"VLM inspector: AUC {vlm['auc']:.2f} (inverted)"); SAVE(fig, "g13_vlm.png")
figs.append(("g13_vlm.png", "The VLM inspector failed", "Mean anomaly score of the Qwen2.5-VL-3B inspector on 15 generated and 15 real clips.", "Real clips get more 'anomalies' than generated ones, so the inspector is worse than useless as a detector; it never enters the verdict."))

fig, ax = plt.subplots(figsize=(7.4, 3.9)); xx = np.arange(len(NM8)); w = .27
for j, (n, d, c) in enumerate((("GenVideo reals only (aug-only model)", r2a, ORD[0]), ("this source never seen (leave-one-out)", diag, RED), ("deployed (all eight seen)", R2, ORD[2]))):
    vals = [100 * d.get(s, np.nan) for s in NM8]; ax.bar(xx + (j - 1) * w, vals, w, color=c, label=n)
    [ax.text(i + (j - 1) * w, v + 1.2, f"{v:.0f}", ha="center", fontsize=6.8) for i, v in enumerate(vals) if np.isfinite(v)]
ax.set_xticks(xx); ax.set_xticklabels([NAMES[k] for k in NM8]); ax.set_ylim(0, 108); ax.set_ylabel("real clips called fake (%)"); ax.set_title("False positives on real video from new sources (held-out halves)")
ax.legend(frameon=False, fontsize=8, loc="upper right"); SAVE(fig, "g14_real_sources.png")
figs.append(("g14_real_sources.png", "Real video from sources not in GenVideo", "Share of held-out real clips from eight new sources that the fused verdict calls fake: trained on GenVideo reals only (first three sources only), with that source alone left out of training, and with all eight in training (deployed).",
             f"Without new sources, nearly all Pexels footage is called fake. With seven others in training, a source never seen drops a long way (Pexels {pre(diag['pexels'])}) and five sources stay at 6% or below; stock and curated footage (Pexels, Mixkit, DAVIS) stays hardest even when trained on."))

conds = [("GenVideo reals", "real", "real_native256"), ("Sora 2/Veo 3/Wan 2", "fake", "fake_native256"), ("Latte", "latte", "latte_upscaled"), ("held-out Pexels", "pexels", "pexels_as_gv")]
fig, ax = plt.subplots(figsize=(7.2, 3.6)); xx = np.arange(len(conds))
ax.bar(xx - .2, [100 * lp[a_]["flagged_fake"] for _, a_, _ in conds], .4, color=LBLUE, label="as recorded"); ax.bar(xx + .2, [100 * lp[b_]["flagged_fake"] for _, _, b_ in conds], .4, color=BLUE, label="encoding history swapped")
for i, (_, a_, b_) in enumerate(conds): ax.text(i - .2, 100 * lp[a_]["flagged_fake"] + 2, f"{100 * lp[a_]['flagged_fake']:.0f}", ha="center", fontsize=8); ax.text(i + .2, 100 * lp[b_]["flagged_fake"] + 2, f"{100 * lp[b_]['flagged_fake']:.0f}", ha="center", fontsize=8)
ax.set_xticks(xx); ax.set_xticklabels([c[0] for c in conds]); ax.set_ylim(0, 112); ax.set_ylabel("flagged as fake (%)"); ax.set_title("Does encoding history explain the errors? (150 clips per bar)")
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2); SAVE(fig, "g15_latte_probe.png")
figs.append(("g15_latte_probe.png", "Encoding history and the errors", "Each pair re-encodes the same clips with another class's encoding history: reals and other fakes re-encoded like Latte (native 256 px, 8 fps), Latte upscaled to a real-like 640 px at 24 fps, held-out Pexels re-encoded like GenVideo reals (640×360, CRF 28).",
             f"The first three pairs barely move (Latte gets harder, not easier), so the Latte misses are about content. Degrading Pexels to GenVideo's quality moves its flag rate from {pre(lp['pexels']['flagged_fake'])} to {pre(lp['pexels_as_gv']['flagged_fake'])}."))

CS = CAL["sources"]; fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.6), sharey=False); xx = np.arange(len(NM8))
a.bar(xx - .2, [100 * CS[k]["fpr_default"] for k in NM8], .4, color=LBLUE, label="threshold 0.5"); a.bar(xx + .2, [100 * CS[k]["k20"]["fpr_mean"] for k in NM8], .4, color=ORD[2], label="calibrated on 20 reals")
a.axhline(5, color=GREY, ls="--", lw=1); a.set_title("False positives in the unseen domain (%)")
b.bar(xx - .2, [100 * CS[k]["tpr_default"] for k in NM8], .4, color=LBLUE, label="threshold 0.5"); b.bar(xx + .2, [100 * CS[k]["k20"]["tpr_mean"] for k in NM8], .4, color=ORD[2], label="calibrated on 20 reals")
b.set_title("Fake recall at that threshold (%)")
for ax_ in (a, b): ax_.set_xticks(xx); ax_.set_xticklabels([NAMES[k] for k in NM8], rotation=45, ha="right", fontsize=7.5)
a.legend(frameon=False, fontsize=7.5); SAVE(fig, "g16_domain_calibration.png")
figs.append(("g16_domain_calibration.png", "Per-domain calibration", "For each real source, the model that never saw it is given 20 known-real clips of that source to set a conformal threshold (target 5% false positives); 200 random draws. Left: false positives on the remaining clips of that source. Right: recall on the held-out fakes at the same threshold.",
             "The false-positive target is met everywhere (left, dashed line). Where the domain looks synthetic to the detector (Mixkit, Pexels, DAVIS) the threshold must rise and recall falls sharply: calibration exposes where the detector cannot separate the classes."))

eps = (0, 2, 4, 8); fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.4), sharey=True)
for ax_, kind, t in ((a, "fake", "Fakes still flagged (evasion)"), (b, "real", "Reals flagged fake (framing)")):
    ax_.plot(eps, [100 * adv[f"{kind}_eps{e}"]["flagged_fake_input"] for e in eps], "o-", color=ORD[2], label="attacked frames fed directly")
    ax_.plot(eps, [100 * adv[f"{kind}_eps{e}"]["flagged_fake_file"] for e in eps], "o--", color=ORD[0], label="delivered as H.264 file")
    ax_.set_xticks(eps); ax_.set_xlabel("attack strength ε (of 255)"); ax_.set_title(t); ax_.set_ylim(-3, 103)
a.set_ylabel("flagged as fake (%)"); a.legend(frameon=False, fontsize=7.5); SAVE(fig, "g17_adversarial.png")
figs.append(("g17_adversarial.png", "White-box attack", f"PGD attack on the deployed model ({adv['fake_eps0']['n']} fakes pushed towards 'real', {adv['real_eps0']['n']} reals towards 'fake'), scored on the attacked frames and after saving them as an H.264 video.",
             "With direct access to the model input, an invisible 2/255 change flips every verdict (solid lines). Video compression undoes part of the weakest attack (dashed), but at 8/255 most fakes still pass and every real clip is framed."))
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
s = [Spacer(1, 30 * mm), P("Graphs", "title"), P("Every chart behind the results of the agentic AI-generated-video detector (v1.0), with what it shows and how to read it", "sub"),
     P(f"{len(figs)} charts, generated from the saved result files in runs/. 'First system' = CLIP final-layer tools on the first window; 'augmentation-only' adds multi-layer CLIP tools, a second "
       "window and recompression augmentation; 'v1' adds three new real sources; 'deployed' trains on eight real sources, ModelScope and noise copies. Balanced accuracy is the mean of fake recall and "
       "real recall at a fixed 0.5 threshold.", "body"), PageBreak()]
for i, (f, t, shows, how) in enumerate(figs, 1):
    s += [KeepTogether([P(f"Figure {i}. {t}", "h1"), fimg(f), P(f"<b>What it shows.</b> {shows}", "body"), P(f"<b>How to read it.</b> {how}", "body")]), CondPageBreak(95 * mm)]
build("docs/Graphs.pdf", s, "Graphs: agentic detection of fully AI-generated video", "Graphs: agentic detection of fully AI-generated video")

# ================================================================ 2. LIMITATIONS
sev = lambda x: f"<b><font color='{ {'High': RED, 'Medium': AMBER, 'Low': GREEN}[x] }'>{x}</font></b>"
lat = v2["Latte"]["fusion_all"]; CS = CAL["sources"]
s = [Spacer(1, 26 * mm), P("Limitations of the System", "title"), P("What the results do and do not show, the evidence for each limit, how far it affects the claims, and what would address it", "sub"),
     P(f"This document is deliberately blunt. The headline results ({pre(LG['bal_acc'])} balanced accuracy on held-out generators) are real measurements, and every limit below constrains how they can be used or cited. "
       "Revised 10 November 2026 for release v1.0 and the work on its limitations that followed. Since 9 November, five more real sources, an external benchmark, per-domain calibration, a white-box attack, a face-swap check and a held-out "
       "faithfulness test were added; after v1.0, a whole-video scan, an input-purification defence, a larger VLM, a revised report guardrail, more stock footage and a production model trained on all generators. "
       "Some limits shrank; several did not. Revised again on 4 December 2026 after stages 7–9: style, re-encoding and adversarial augmentation against a matched baseline, "
       "a framing test and structured report claims.", "body"),
     P("Summary", "h1"),
     table([["#", "Limitation", "Severity", "Effect on the claims"],
            ["1", "Real video from unfamiliar sources is often called fake", sev("High"), f"Up to {pre(max(diag.values()))} false positives on a source never trained on; polished footage {pre(R2['davis'])} to {pre(R2['mixkit'])} even when trained on "
             f"({pre(prod['real']['real2_fpr']['fusion_all']['mixkit'])} to {pre(prod['real']['real2_fpr']['fusion_all']['pexels'])} for the production model); re-encoding still adds ~17 points; style and re-encoding augmentation do not fix it"],
            ["2", "Style and content bias", sev("High"), f"Appearance statistics alone reach AUC {sc['lowlevel']['logo_macro_auc']:.2f}; limit 1 is the consequence"],
            ["3", "The headline depends on the test protocol", sev("High"), f"{pre(LG['bal_acc'])} (16 held out singly) vs {pre(SP['bal_acc'])} (4 held out together); target met only in the first"],
            ["4", "Not robust to a white-box attacker", sev("High"), "A 2/255 perturbation flips every verdict on direct input; input purification stops only an attacker who ignores it, and adversarial training on 400 clips does not change that"],
            ["5", "Latte (low-resolution generator) is consistently weak", sev("Medium"), f"{pre(PER_GEN['Latte'])} recall on the stress test; most of its shortfall"],
            ["6", "Per-domain calibration costs recall", sev("Medium"), "Fixes false positives in a new domain, but recall falls to 22-40% where the domain looks synthetic"],
            ["7", "Recall drops under heavy compression", sev("Medium"), f"Fake recall {pre(rob['h264_crf35']['tpr'])} at H.264 CRF 35 (clean {pre(rob['clean']['tpr'])})"],
            ["8", "The LLM planner and retrieval add little", sev("Medium"), "Architecture is functional, but the benefit is not demonstrated"],
            ["9", "The VLM inspector failed validation", sev("Medium"), f"Excluded from the verdict (AUC {vlm['auc']:.2f}; {vlm3['auc']:.2f} with a larger model); its notes are not reliable evidence"],
            ["10", "Report guardrail checks patterns, not meaning", sev("Medium"), f"{faith4['held_out_frozen_rules']['kept_unfaithful']} of {faith4['held_out_frozen_rules']['kept']} free-text claims unfaithful on the latest held-out reports; structured claims (default) 0 of {rep5['kept']}, but they only restate scores"],
            ["11", "Statistical depth is limited in places", sev("Low"), "Single runs and small samples outside the two main protocols; one annotator; reused test sets"],
            ["12", "Scope: video-level, full-synthesis only", sev("Low"), "No face-swap measurement beyond five pairs; no audio; the verdict uses the first ~4 s (--scan covers the rest)"],
            ["13", "Very small or re-framed real video is often called fake", sev("Medium"), f"New-source reals flagged {pre(frame['lowres_96p']['real_new_sources']['flagged_fake'])} at 96p and "
             f"{pre(frame['vertical_blur']['real_new_sources']['flagged_fake'])} in social-media vertical framing, against {pre(frame['native']['real_new_sources']['flagged_fake'])} native"]], [8, 66, 18, 82]), PageBreak()]
s += [P("1. Data limitations", "h1"),
      P(f"<b>1.1 Real video from unfamiliar sources (High).</b> Trained on GenVideo reals only, the detector called {pre(r2a['pexels'])} of held-out Pexels stock clips fake. The deployed model trains on half of "
        f"each of eight real sources and flags {pre(R2['all'])} of their held-out halves, but stock and curated footage stays at {pre(R2['davis'])} to {pre(R2['mixkit'])}. When a source is left out of training "
        f"entirely, its rate rises to {', '.join(f'{NAMES[k]} {pre(diag[k])}' for k in NM8)}. Diversity helps (an unseen Pexels was {pre(LSOO_v1['Pexels']['pexels'])} with only two other sources in training), "
        "but eight sources are not coverage of real-world footage. A production model trained on 1,359 more stock clips and on re-encoded copies of real footage brings Mixkit and Pexels to "
        f"{pre(prod['real']['real2_fpr']['fusion_all']['mixkit'])} and {pre(prod['real']['real2_fpr']['fusion_all']['pexels'])}, still the highest of the eight, and re-encoding a held-out Pexels clip still raises its "
        f"false-alarm rate from {pre(prodp['real']['pexels']['flagged_fake'])} to {pre(prodp['real']['pexels_as_gv']['flagged_fake'])} ({pre(prodp['base']['pexels_as_gv']['flagged_fake'])} without the re-encoded copies). "
        f"Augmentation is not a substitute: against the v1.0 recipe retrained on the same data, style augmentation lowered an unseen Pexels from {pre(aug_lsoo['base4']['pexels'])} to "
        f"{pre(aug_lsoo['style']['pexels'])} but raised an unseen DAVIS from {pre(aug_lsoo['base4']['davis'])} to {pre(aug_lsoo['style']['davis'])}, and adding re-encoded copies on top returned Pexels to "
        f"{pre(aug_lsoo['sr']['pexels'])}; the extra stock clips alone had cut it from {pre(aug_lsoo['final']['pexels'])}. "
        "<b>Remedy:</b> more, deliberately different real sources; leave-one-source-out reporting; per-domain calibration (1.2)."),
      P(f"<b>1.2 Calibration has a price (Medium).</b> Twenty known-real clips of a new domain bring its false-positive rate to about 5% for every source, but where the domain looks synthetic the threshold "
        f"must rise and recall on fakes falls (Mixkit {pre(CS['mixkit']['tpr_default'])} to {pre(CS['mixkit']['k20']['tpr_mean'])}, Pexels {pre(CS['pexels']['tpr_default'])} to {pre(CS['pexels']['k20']['tpr_mean'])}). "
        "Fewer than 19 clips give no threshold at all, and a single draw can land at 10 to 13% false positives."),
      P("<b>1.3 Datasets not used (Medium).</b> DeeperForensics-1.0, FaceForensics++ and DeepSpeak need access requests, so there is no face-swap measurement beyond five public pairs; GenVidBench's real "
        "videos (49 and 80 GB archives) were not downloaded, so its fakes are tested but its reals are not."),
      P("<b>1.4 Short analysis window (Low).</b> The verdict is based on the first 2 s (16 frames at 8 fps) and, when long enough, a second 2 s window. <font name='NM'>--scan</font> scores every 2 s "
        f"window and finds generated content that starts later ({pre(scan['splice']['scan_2'])} of real-then-fake splices), but flags {pre(scan['real']['scan_2'])} of real clips and "
        f"{pre(scan['real_real']['scan_2'])} of cuts between two real clips, so it is reported as a timeline next to the verdict, not as the verdict.")]
s += [fimg("g14_real_sources.png", 150), P("Figure A. False positives on held-out real clips from eight new sources (limitation 1.1).", "note"), PageBreak()]
s += [P("2. Evaluation limitations", "h1"),
      P(f"<b>2.1 The headline depends on the protocol (High).</b> Holding out one generator at a time gives {pre(LG['bal_acc'])} balanced accuracy (AUC {LG['auc']:.3f}, 3 seeds). "
        f"Holding out Sora 2, Veo 3, Latte and Wan 2 together gives {pre(SP['bal_acc'])} (AUC {SP['auc']:.3f}). The 92% target is met only under the first protocol; quoting the first number without the protocol would overstate the result."),
      P(f"<b>2.2 Latte (Medium).</b> Leave-one-out balanced accuracy for Latte is {pre(lat['bal_acc'])} (95% CI {pre(CI['generators']['Latte']['bal_acc_ci95'][0])} to {pre(CI['generators']['Latte']['bal_acc_ci95'][1])}), "
        f"and in the stress test only {pre(PER_GEN['Latte'])} of its fakes are caught; it is 39% of the held-out fakes there. A re-encoding experiment rules out its resampling history as the cause (Figure B). "
        "Each broadening of the real training data made Latte worse, probably because its short, low-motion 256-pixel clips resemble some of the new real footage."),
      P(f"<b>2.3 Statistical depth (Low).</b> LOGO and the stress test have 3 seeds (std {100 * LG_std:.1f} and {100 * SP['std']:.1f} point). Leave-one-source-out, ablations, robustness, the attack and the probes are single runs; "
        "the attack uses 60 clips (and 30 for the defence), the VLM test 30, the report tests 4 × 30, the scan 4 × 60, the framing test 120 + 120 and the face-swap check 5 pairs; every stage 7–9 comparison is one seed. The same 1,159 GenVideo test reals and 2,196 new-source held-out reals are reused in every fold. "
        "Report faithfulness was labelled by one annotator. Retrieval's authored queries were written with the knowledge base.")]
s += [fimg("g15_latte_probe.png", 140), P("Figure B. Swapping encoding histories (limitation 2.2).", "note"), PageBreak()]
s += [P("3. Method limitations", "h1"),
      P(f"<b>3.1 Style and content bias (High).</b> Raw container metadata ranks every fake above every real (AUC {sc['meta']['logo_macro_auc']:.3f}), so the pipeline normalises every clip, at training and at run time. "
        f"Even so, colour, sharpness and edge statistics of the normalised frames reach AUC {sc['lowlevel']['logo_macro_auc']:.3f} and call 12 to 44% of new-source reals fake. Audio presence is a collection "
        "shortcut that flips between datasets, so audio is not used."),
      P(f"<b>3.2 Adversarial robustness (High).</b> A white-box PGD attack with an invisible 2/255 perturbation flips every verdict when the attacker controls the model input. Delivered as an H.264 file, "
        f"the attack still hides {pre(1 - adv['fake_eps8']['flagged_fake_file'])} of fakes at 8/255 and frames every real clip. The attack does not optimise through the codec, so a determined attacker would do better. "
        f"Randomised input purification (--purify) restores {pre(advd['fake']['naive_def']['4'])} fake recall at 4/255 when the attacker ignores it, but an adaptive attacker that optimises through it "
        f"brings fake recall to {pre(advd['fake']['adaptive_def']['4'])} and flags {pre(advd['real']['adaptive_def']['4'])} of reals at 4/255, and the defence costs "
        f"{100 * (advd['clean']['undefended']['bal_acc'] - advd['clean']['defended']['bal_acc']):.0f} points of clean accuracy. Adversarial training on PGD copies of 400 training clips made only the linear CLIP probe robust: the fused verdict still flips on every "
        f"clip given direct input, while attacked files delivered as H.264 are now caught ({pre(adv_t['fake_eps8']['flagged_fake_file'])} at 8/255) against an attack that does not optimise through the codec. "
        "Anyone deploying the detector against adaptive adversaries should treat it as unhardened."),
      P(f"<b>3.3 Compression robustness (Medium).</b> Ranking quality is stable (AUC {min(v['auc'] for v in rob.values()):.3f} or above under all 12 perturbations, five of them unseen), but fake recall at the "
        f"fixed threshold falls to {pre(rob['h264_crf35']['tpr'])} at H.264 CRF 35 (clean {pre(rob['clean']['tpr'])}). Before augmentation it was 46 to 52%."),
      P(f"<b>3.4 The agent adds little (Medium).</b> The LLM planner reaches the same accuracy as a hand-written rule policy ({pre(abl_llm['full_agent']['bal_acc'])} vs {pre(abl_llm['scripted_agent']['bal_acc'])} on the 200-clip subset) "
        f"at about {abl_llm['full_agent']['wall_s_per_video'] / abl_llm['scripted_agent']['wall_s_per_video']:.0f}× the time. The agent saves tool calls ({abl['scripted_agent']['mean_calls']:.1f} vs {abl['tools_only_2win']['mean_calls']:.1f}) "
        "but does not improve accuracy: the remaining errors are fakes that every tool scores as real, which escalation cannot fix."),
      P(f"<b>3.5 Retrieval and case memory change no decision (Medium).</b> Adding them changes balanced accuracy by {100 * abs(abl['+rag']['bal_acc'] - abl['tools_only_2win']['bal_acc']):.1f} point. "
        f"Retrieval only adds context to the report; on the agent's real queries BM25 is precise ({RETU['bm25']['precision@3']:.2f} precision@3), the dense retriever is not ({RETU['dense']['precision@3']:.2f})."),
      P(f"<b>3.6 The VLM inspector failed validation (Medium).</b> On 30 clips its anomaly score gives AUC {vlm['auc']:.2f}, inverted: it reported anomalies on more real clips than generated ones. "
        f"Qwen3-VL-4B on the same clips is at chance (AUC {vlm3['auc']:.2f}), and asked directly for a likelihood it answers 0.85-0.95 for every clip. It never enters the fused probability and is off by default."),
      P("<b>3.7 Backbone (Low).</b> The CLIP backbone is frozen. Fine-tuning its last four blocks raised AUC but not balanced accuracy and lowered external recall; full fine-tuning did not fit the 6 GB GPU.")]
s += [fimg("g17_adversarial.png", 140), P("Figure C. White-box attack: fakes still flagged and reals flagged (limitation 3.2).", "note"), PageBreak()]
s += [P("4. Report-generation limitations", "h1"),
      P(f"<b>4.1 The guardrail checks patterns, not meaning (Medium).</b> On two samples of 30 videos the report writer produced {rep['raw']} and {rep3['raw']} claims. None had an invalid citation or a number "
        f"that disagreed with the evidence; the guardrail removed {rep['dropped']} and {rep3['dropped']} for universal quantifiers, misbound values, qualifiers and verdict wording. Every claim was then labelled by hand. "
        f"On the first held-out sample, 6 of 91 kept claims (6.6%) were still wrong in meaning; the rules were revised and frozen, and on a third sample "
        f"{faith4['held_out_frozen_rules']['kept_unfaithful']} of {faith4['held_out_frozen_rules']['kept']} kept claims ({pre(faith4['held_out_frozen_rules']['kept_unfaithful_rate'])}; upper 95% bound 8.8%) are, "
        "for example a 0.999 score bound to frames that are 1.000. The reports restate tool scores with little interpretation. "
        f"Since 12 November the default is structured claims: the LLM selects a claim kind and evidence ids, and code writes the sentence. On a fourth sample, {rep5['kept']} kept claims "
        "contained no unfaithful one, but they restate scores by design."),
      P("5. Scope limitations", "h1"),
      *[Paragraph(t, st["bul"], bulletText="•") for t in [
          "The system estimates the likelihood that a video is <b>fully AI-generated</b>. It does not detect face swaps or partial edits (five public face-swap pairs were not separated), and a low probability is <b>not proof of authenticity</b>.",
          "Not tested: audio, generators released after the data was collected, GenVidBench's real videos. Framing was tested on 240 clips: portrait crops and pillarboxing are handled, "
          "letterbox bars cost fake recall, and very low resolution or blurred-background vertical framing makes real footage look fake (limitation 13).",
          "The system is research software and should not be the sole basis for consequential decisions about people or content; limits 1.1 and 3.2 show it can call large fractions of polished footage fake and can be fooled by an attacker."]],
      P("6. Engineering limitations", "h1"),
      *[Paragraph(t, st["bul"], bulletText="•") for t in [
          "Heavy jobs must be run one at a time on a 15 GB machine; feature banks are memory-mapped so the eight-source data fits.",
          "GPU inference of the local LLMs needs a CUDA build of llama.cpp; the Docker image is CPU-only and was built in CI, not on the development machine (no root).",
          "86 unit tests cover normalisation, metrics, the guardrail, the agent, calibration, the API, the splits and the scan summary; the trained models and LLM prompts are not unit tested.",
          "Author names are not yet set; the code is MIT-licensed, the released weights inherit the datasets' non-commercial terms."]],
      P("7. What would reduce these limits, in order of value", "h1"),
      table([["Step", "Addresses"], ["Add more, deliberately different real sources; report leave-one-source-out false-positive rates", "1"], ["Ship per-domain calibration with deployments and report recall at the calibrated threshold", "1, 6"],
             ["Collect more short, low-resolution, low-motion fakes (Latte-like)", "5"], ["Adversarial training at scale, regenerated against the model being trained and measured with an attack through the codec (purification and 400 copies were not enough)", "4"],
             ["Calibrate on, or refuse, very low-resolution and re-framed footage", "13"],
             ["Face-swap control on FaceForensics++ / DeeperForensics / DeepSpeak once access is granted", "12"],
             ["Replace the LLM planner with the rule policy, or give it a decision it can influence", "8"], ["A semantic check for reports and a second annotator", "10, 11"], ["Keep the VLM out of claims (two models failed validation)", "9"]], [140, 34])]
build("docs/Limitations.pdf", s, "Limitations of the agentic AI-generated-video detector", "Limitations of the system")

# ================================================================ 3. REFERENCES AND DATA
BIB = bib_entries()
s = [Spacer(1, 26 * mm), P("References and Data Used", "title"), P("Datasets, pretrained models, software, hardware and the literature behind the system", "sub"),
     P("Everything the experiments consumed or built on, with the exact amounts used. Licences are stated as recorded on each source page where known; they were not independently verified and should be checked before redistribution or commercial use. "
       "The released model weights inherit the most restrictive terms among the training datasets: non-commercial research use.", "body"),
     P("1. Datasets used", "h1"),
     table([["Dataset", "Source", "Clips used", "Role"],
            ["GenVideo (10 shards of a community mirror of the 50k set)", "Hugging Face: sshaiton/GenVideo-50k-shard (shards 0 to 9); card lists the MIT licence", "12,015 (6,053 real, 5,962 fake; 10 generators)", "Train / val / test"],
            ["Sora 2, Veo 3, Kling, Wan 2, HunyuanVideo", "Hugging Face: 34data/gen-videos-{sora2, veo3, kling, wan2, hunyuanvideo}", "302 / 314 / 300 / 300 / 1,517 fake", "Held-out generators"],
            ["GenVidBench subset", "Hugging Face: jian-0/GenVidBench (OpenAI_Sora.zip, keling.zip, Pair1/ms.rar, Pair2/mora.rar)", "51 Sora, 269 Kling, 500 Mora, 1,000 ModelScope fake", "External test; ModelScope half in training"],
            ["Pexels stock footage", "Hugging Face: zengxianyu/open-sora-pexels-subset (Pexels licence)", "575 real (+143 for the production model)", "317 train / 258 held out (+73 / 70)"],
            ["Mixkit stock footage", "Hugging Face: FastVideo/Mixkit-Src (one clip per stock video)", "600 real (+1,216 for the production model)", "290 train / 310 held out (+580 / 636)"],
            ["DAVIS 2017 (480p)", "Hugging Face: emirkisa/DAVIS-2017-480p-mp4", "90 real", "52 train / 38 held out"],
            ["Something-Something v2 (240p)", "Hugging Face: jayzhu486/Something_Something_V2_240p (original licence research-only)", "1,000 real", "506 train / 494 held out"],
            ["Australian dashcam driving", "Hugging Face: qutegocentric/Australian_Roads_Dashcam_Driving", "128 real", "62 train / 66 held out"],
            ["HMDB51", "Hugging Face: divm/hmdb51 (check the original release for terms)", "1,000 real", "498 train / 502 held out"],
            ["Charades", "Hugging Face: jinyoungkim/Charades (non-commercial)", "400 real", "179 train / 221 held out"],
            ["EPIC-KITCHENS-100", "Hugging Face: lightly-ai/epic-kitchens-100-clips (non-commercial)", "600 real", "293 train / 307 held out"],
            ["Face-swap samples (scope check only)", "Hugging Face: UniDataPro/deepfake-videos-dataset (CC BY-NC-ND 4.0)", "5 pairs", "Out-of-scope check"],
            ["<b>Total in the manifest</b>", "", f"<b>{len(man):,}</b>", ""]], [42, 66, 36, 30]),
     P("Not used: GenVidBench's real archives (49 and 80 GB), DeeperForensics-1.0 and FaceForensics++ (access requests), DeepSpeak (gated). Video files are not redistributed with this project.", "note"),
     P("2. Clips per source and split", "h1")]
grp_s = pd.Series(grp, name="g"); tb = pd.crosstab(grp_s, man.split); tb["total"] = tb.sum(1)
cols = [c for c in ("train", "val", "test", "test2", "unseen_test", "ext_test") if c in tb]
rows = [["Source", *[{"unseen_test": "held out entirely", "test2": "test2 (held out)", "ext_test": "external test"}.get(c, c) for c in cols], "total"]] + [[g, *[int(r[c]) for c in cols], int(r["total"])] for g, r in tb.sort_values("total", ascending=False).iterrows()]
s += [table(rows, [38, 17, 14, 15, 22, 24, 22, 18]), P("Splits use seed 1337: GenVideo clips are split 70/10/20 per generator, except Pika and Latte (and all five modern generators), which are held out entirely. New-source reals and ModelScope are split by an MD5 hash of the path; test2 and ext_test are never trained on.", "note"), PageBreak()]
s += [P("3. Native video formats (why normalisation was needed)", "h1"),
      table([["Source", "Native resolution", "Frame rate", "Typical duration"], ["Real (GenVideo)", "mostly 640×360", "24 fps", "about 10 s"], ["GenVideo fakes (various)", "256 to 1,024 px wide", "mostly 7 to 10 fps", "about 4 s"],
             ["Latte", "256×256", "8 fps", "2 s"], ["Sora 2", "1280×704", "30 fps", "about 15 s"], ["Veo 3", "1280×720", "24 fps", "8 s"], ["Kling", "1440×1440", "24 fps", "about 10 s"],
             ["Wan 2", "1280×720", "30 fps", "about 15 s"], ["HunyuanVideo", "848×480", "10 fps", "about 15 s"], ["Pexels (real)", "mostly 1920×1080, landscape or portrait", "24 to 30 fps", "median 12 s (3 to 59 s)"],
             ["HMDB51 (real)", "320 to 432 × 240", "30 fps", "median 2.6 s (1 to 11 s)"], ["Something-Something v2 (real)", "320 to 428 × 240", "12 fps", "median 3.8 s (1 to 6 s)"]], [52, 50, 38, 34]),
      P("Measured with ffprobe on samples of each source (40 clips per new real source; the five sources added on 10 November and GenVidBench were not profiled). Raw metadata alone ranks fakes above reals perfectly, so every clip is normalised: 16 frames at 8 fps, centre square crop, area resize to 256 px, common JPEG round trip.", "note"),
      P("4. Pretrained models and software", "h1"),
      table([["Component", "Model / library", "Version or source"],
             ["Frame embeddings", "CLIP ViT-L/14 (OpenAI weights) via open_clip", "open_clip_torch 3.3.0"], ["Second backbone (evaluated, dropped)", "DINOv2 ViT-B/14 (lvd142m) via timm", "timm 1.0.30"],
             ["Agent and report LLM", "Qwen3-4B-Instruct-2507, Q4_K_M GGUF", "Hugging Face: unsloth/Qwen3-4B-Instruct-2507-GGUF"], ["Vision-language inspector", "Qwen2.5-VL-3B-Instruct Q4_K_M + mmproj-F16; Qwen3-VL-4B-Instruct Q4_K_M + mmproj-F16 (default when present)", "Hugging Face: unsloth/Qwen2.5-VL-3B-Instruct-GGUF; Qwen/Qwen3-VL-4B-Instruct-GGUF"],
             ["LLM runtime", "llama.cpp via llama-cpp-python, CUDA build", "llama_cpp_python 0.3.36; CUDA 13.4 toolkit"], ["Text embeddings", "bge-small-en-v1.5 via sentence-transformers", "sentence-transformers 6.2.0"],
             ["Vector store, keyword search", "Qdrant (embedded), BM25", "qdrant-client 1.20.0; rank-bm25 0.2.2"], ["Agent orchestration", "LangGraph", "langgraph 1.2.18"],
             ["Tool models", "LightGBM, scikit-learn, PyTorch", "lightgbm 4.7.0; scikit-learn 1.9.1; torch 2.14.1 (CUDA 13)"], ["Video processing", "FFmpeg (libx264, libx265, libvpx-vp9, SVT-AV1)", "system package"],
             ["API and packaging", "FastAPI, uvicorn, Docker (CPU image)", "versions in requirements-lock.txt"],
             ["Other", "OpenCV, NumPy, pandas, Gradio, ReportLab, Matplotlib", "5.0.0; 2.5.4; 2.3.3; 6.31.0; 5.1.0; 3.11.2"]], [44, 70, 60]),
      P("5. Hardware and settings", "h1"),
      *[Paragraph(t, st["bul"], bulletText="•") for t in ["NVIDIA GeForce RTX 3060 Laptop GPU (6 GB), 15 GB RAM, 12 CPU threads, Linux; Python 3.14 (CI and the clean-install check use Python 3.12).",
                                                         "Seeds: manifest 1337; ablation and robustness samples 7; Latte probe 11; adversarial 5; training seeds 0, 1, 2 (stress test and LOGO); LLMs run greedy (temperature 0, seed 0).",
                                                         "Fixed decision threshold of 0.5 everywhere; fusion calibrated on out-of-fold, generator-held-out scores; nothing tuned on held-out data."]], PageBreak()]
s += [P("6. References", "h1"), *[Paragraph(f"[{i}] {fmt_ref(BIB[k])}", st["ref"]) for i, k in enumerate(sorted(BIB, key=lambda k: BIB[k].get("author", k).split(",")[0].lower()), 1)],
      P("Every entry is in docs/references.bib and was checked against the publisher, proceedings or arXiv page on 9 November 2026. Software: llama.cpp (github.com/ggml-org/llama.cpp), LangGraph (github.com/langchain-ai/langgraph), qdrant-client.", "note"),
      P("7. Files in this project", "h1"),
      table([["What", "Where"], ["Code", "deepfake/, scripts/, tests/ (git repository, MIT licence)"], ["Manifest and splits", "data/manifest/synthetic.csv (GenVideo + generators from python -m deepfake.data.synth_manifest; later sources appended by scripts/extract_real2.py and scripts/append_sources.py)"],
             ["Trained system", "models/system2.joblib (deployed; GitHub release v1.0.0); system2_v1 and earlier models for comparison"],
             ["Raw results and logs", "runs/*.json, runs/*.csv, runs/logs/; earlier results in runs/archive_v1/"], ["Documents", "README.md, docs/FINAL_REPORT.md, docs/paper.md, docs/references.bib, docs/*.pdf"], ["Knowledge base", "docs/kb/chunks.md (28 chunks)"]], [44, 130])]
build("docs/References_and_Data.pdf", s, "References and data used", "References and data used")
