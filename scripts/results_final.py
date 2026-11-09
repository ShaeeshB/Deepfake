"""Final measured results, loaded once from runs/ for the PDF / figure scripts (import *).

Deployed model = models/system2.joblib (recompression + noise augmentation, GenVideo + new-source training reals).
  v2 / LG          leave-one-generator-out, deployed (runs/logo2_results_final.json) and its macro fusion summary
  va, vn, v1       LOGO of the augmentation-only model, the no-augmentation model and the first system
  E / SP / SEL     system split, 3 seeds (runs/system2_eval_noise.json): fusion mean (+ std), nested-CV-selected fusion
  R2, logo_r2      new-source test2 false-positive rate of the deployed fusion: split (3-seed mean), LOGO (15-fold mean)
  r2a, r2n         the same rate for the augmentation-only and no-augmentation models (neither saw any new source)
  LSOO             leave-one-real-source-out (one seed)
  lp               Latte / Pexels re-encoding probe;  rob1 / robA / rob3  robustness (first system / aug-only / deployed)
  abl, abl_llm     ablations on the deployed model;  rep, vlm, ret  reports, VLM and retrieval evaluations
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("runs"); J = lambda n: json.load(open(R / n))
SRC = ("pexels", "hmdb51", "ssv2", "all")


def macro(res, k):
    return {q: float(np.mean([res[g][k][q] for g in res])) for q in ("auc", "tpr", "tnr", "bal_acc", "ece")}


v1, v2, va, vn = J("logo_results.json"), J("logo2_results_final.json"), J("logo2_results_aug.json"), J("logo2_results_noaug.json")
LG = macro(v2, "fusion_all")
logo_r2 = {s: float(np.mean([v2[g]["real2_fpr"]["fusion_deployed"][s] for g in v2])) for s in SRC}

E = J("system2_eval_noise.json"); SEEDS = [k for k in E if k.isdigit()]
seedmean = lambda k: {q: float(np.mean([E[s][k][q] for s in SEEDS])) for q in ("auc", "tpr", "tnr", "bal_acc", "ece")}
SP = {**seedmean("fusion_all"), "std": float(np.std([E[s]["fusion_all"]["bal_acc"] for s in SEEDS]))}
SEL = seedmean("fusion_selected"); sp_tool = seedmean
R2 = {s: float(np.mean([E[k]["real2_fpr"]["fusion_deployed"][s] for k in SEEDS])) for s in SRC}

_sc = pd.read_csv(R / "real2_scores.csv"); _man = pd.read_csv("data/manifest/synthetic.csv")
_sc = _sc[_sc.path.map(_man[_man.source_dataset.isin(SRC[:3])].set_index("path").split) == "test2"]
r2a = {s: float((g.p_aug >= 0.5).mean()) for s, g in _sc.groupby("source")}; r2a_all = float((_sc.p_aug >= 0.5).mean()); r2a["all"] = r2a_all
r2n = {s: float((g.p_noaug >= 0.5).mean()) for s, g in _sc.groupby("source")}; r2n_all = float((_sc.p_noaug >= 0.5).mean()); r2n["all"] = r2n_all

LSOO = {n: J(f"system2_eval_lsoo_{k}.json")["0"]["real2_fpr"]["fusion_deployed"] for n, k in (("Pexels", "pexels"), ("HMDB51", "hmdb51"), ("SSv2", "ssv2"))}
lp = J("latte_probe.json")
rob1 = J("robustness.json"); _r3 = J("robustness3.json"); rob3, robA, robR = _r3["noise"], _r3["aug"], _r3["real2"]
abl, abl_llm = J("ablation2_full.json"), J("ablation2_llm.json")
rep, vlm, ret = J("report_eval2.json"), J("vlm_eval.json"), J("retrieval.json")

_a = abl_llm
RQ2 = (f"on the 200-clip subset the LLM agent reaches {100 * _a['full_agent']['bal_acc']:.1f} % balanced accuracy with {_a['full_agent']['mean_calls']:.1f} tool calls "
       f"and {_a['full_agent']['wall_s_per_video']:.2f} s per clip, against {100 * _a['scripted_agent']['bal_acc']:.1f} % with {_a['scripted_agent']['mean_calls']:.1f} calls "
       f"and {_a['scripted_agent']['wall_s_per_video']:.2f} s for the scripted rules, and {100 * _a['tools_only_2win']['bal_acc']:.1f} % with "
       f"{_a['tools_only_2win']['mean_calls']:.1f} calls for run-all. The agent saves most tool calls; the LLM planner does <b>not</b> beat the rules.")
