"""Figures for the paper from runs/*.json: first system vs augmentation-only model vs final deployed model.
  logo_per_generator.png   runs/logo_results.json, runs/logo2_results_aug.json, runs/logo2_results_final.json
  robustness.png           runs/robustness.json (first system, n = 100) and runs/robustness3.json (final model, 160 fake + 160 real)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("docs/figures"); out.mkdir(parents=True, exist_ok=True)
L = lambda n: json.load(open(Path("runs") / n))
v1, va, vf = L("logo_results.json"), L("logo2_results_aug.json"), L("logo2_results_final.json")
r1, r3 = L("robustness.json"), L("robustness3.json")["noise"]

gens = sorted(vf, key=lambda g: vf[g]["fusion_all"]["bal_acc"]); y = range(len(gens))
fig, ax = plt.subplots(figsize=(7.5, 5.2))
ax.barh([i + 0.27 for i in y], [100 * v1[g]["fusion"]["bal_acc"] for g in gens], height=0.27, color="#c9d6e8", label="first system")
ax.barh([i for i in y], [100 * va[g]["fusion_all"]["bal_acc"] for g in gens], height=0.27, color="#7f9fc9", label="+ augmentation (GenVideo reals)")
ax.barh([i - 0.27 for i in y], [100 * vf[g]["fusion_all"]["bal_acc"] for g in gens], height=0.27, color="#1f4e8c", label="final (+ new real sources, noise aug)")
ax.set_yticks(list(y)); ax.set_yticklabels(gens); ax.axvline(92, color="#c0392b", ls="--", lw=1, label="92 % target"); ax.set_xlim(60, 100)
ax.set_xlabel("balanced accuracy at threshold 0.5 (%)"); ax.set_title("Leave-one-generator-out: fusion, each generator held out")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(out / "logo_per_generator.png", dpi=160); plt.close(fig)

names = list(r3); x = range(len(names)); unseen = [r3[n].get("unseen", False) for n in names]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
for ax, key, title in ((axes[0], "auc", "AUC (ranking)"), (axes[1], "tpr", "fake recall at threshold 0.5")):
    ax.plot([i for i, n in enumerate(names) if n in r1], [r1[n][key] for n in names if n in r1], "o--", color="#9db4d1", label="first system (n = 100)")
    ax.plot(list(x), [r3[n][key] for n in names], "o-", color="#1f4e8c", label="final model (n = 320)")
    for i, u in enumerate(unseen):
        if u: ax.axvspan(i - 0.4, i + 0.4, color="#f4d3d3", lw=0, zorder=0)
    ax.set_xticks(list(x)); ax.set_xticklabels(names, rotation=40, ha="right", rotation_mode="anchor"); ax.set_title(title)
    ax.set_ylim(0.4 if key == "tpr" else 0.9, 1.0); ax.legend(fontsize=8, loc="lower left")
fig.suptitle("Robustness: shaded = perturbation family never seen in training augmentation"); fig.tight_layout()
fig.savefig(out / "robustness.png", dpi=160); plt.close(fig); print("figures written")
