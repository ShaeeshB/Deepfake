"""Figures for the paper and PDFs, from runs/ via scripts/results_final.py: first system vs augmentation-only vs deployed v1.0.
  logo_per_generator.png   leave-one-generator-out balanced accuracy per generator (deployed: 3-seed mean with 95 % bootstrap CI)
  robustness.png           AUC and fake recall under 12 perturbations: first system (n = 100), v1 and deployed (n = 320, same clips)
Colours: one ordinal blue ramp (older -> lighter), validated with the dataviz palette checker (light-end contrast 2.06:1).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.results_final import CI, rob, rob1, rob_v1, v1, v2, va

BLUE = ("#86b6ef", "#3987e5", "#104281")              # ordinal: first system, intermediate model, deployed
INK, MUTED, GRID, BAND, TARGET = "#1f1f1e", "#6b6b68", "#e4e4e1", "#efefec", "#9a9a96"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
out = Path("docs/figures"); out.mkdir(parents=True, exist_ok=True)

# ---- LOGO per generator ----------------------------------------------------------------------------------------------
gens = sorted(v2, key=lambda g: v2[g]["fusion_all"]["bal_acc"]); y = list(range(len(gens))); h = 0.26
fig, ax = plt.subplots(figsize=(7.5, 5.6))
for off, res, key, c, lab in ((h, v1, "fusion", BLUE[0], "first system (15 generators, 1 seed)"),
                              (0, va, "fusion_all", BLUE[1], "augmentation-only, GenVideo reals (15 generators, 1 seed)")):
    ys = [i + off for i, g in enumerate(gens) if g in res]
    ax.barh(ys, [100 * res[g][key]["bal_acc"] for g in gens if g in res], height=h * 0.85, color=c, label=lab)
lo = [100 * (v2[g]["fusion_all"]["bal_acc"] - CI["generators"][g]["bal_acc_ci95"][0]) for g in gens]
hi = [100 * (CI["generators"][g]["bal_acc_ci95"][1] - v2[g]["fusion_all"]["bal_acc"]) for g in gens]
ax.barh([i - h for i in y], [100 * v2[g]["fusion_all"]["bal_acc"] for g in gens], height=h * 0.85, color=BLUE[2],
        xerr=[lo, hi], error_kw=dict(ecolor=INK, lw=0.8, capsize=1.5), label="deployed v1.0 (16 generators, 3 seeds, 95 % CI)")
ax.axvline(92, color=TARGET, ls="--", lw=1, label="92 % target")
ax.set_yticks(y); ax.set_yticklabels(gens); ax.set_xlim(60, 100); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_xlabel("balanced accuracy at threshold 0.5 (%)"); ax.set_title("Leave-one-generator-out: each generator held out from training", loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=2, fontsize=8)
fig.tight_layout(); fig.savefig(out / "logo_per_generator.png", dpi=160); plt.close(fig)

# ---- robustness ------------------------------------------------------------------------------------------------------
names = list(rob); x = list(range(len(names)))
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True)
for ax, key, title, ylo in ((axes[0], "auc", "AUC (ranking)", 0.9), (axes[1], "tpr", "fake recall at threshold 0.5", 0.4)):
    for i, n in enumerate(names):
        if rob[n].get("unseen"): ax.axvspan(i - 0.45, i + 0.45, color=BAND, lw=0, zorder=0)
    ax.plot([i for i, n in enumerate(names) if n in rob1], [rob1[n][key] for n in names if n in rob1], "o--", color=BLUE[0], lw=2, ms=5,
            label="first system (n = 100)")
    ax.plot(x, [rob_v1[n][key] for n in names], "o-", color=BLUE[1], lw=2, ms=5, label="v1 (n = 320)")
    ax.plot(x, [rob[n][key] for n in names], "o-", color=BLUE[2], lw=2, ms=5, label="deployed v1.0 (n = 320)")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=40, ha="right", rotation_mode="anchor"); ax.set_title(title, loc="left")
    ax.set_ylim(ylo, 1.0); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.legend(fontsize=8, loc="lower left")
fig.suptitle("Robustness to perturbations (shaded: no augmentation covers this perturbation)", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(out / "robustness.png", dpi=160); plt.close(fig); print("figures written")
