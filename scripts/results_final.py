"""Final measured results, loaded once from runs/ for the figure and PDF scripts (import *).

Deployed model = models/system2.joblib (v1.0 release): recompression + noise augmentation; GenVideo reals plus the training halves of
eight new real sources; ModelScope's training half among the fakes. "v1" is the 9 November model (three new real sources).
  v2 / LG / LG_std   leave-one-generator-out of the deployed model: per-generator metrics averaged over 3 seeds, macro fusion summary
  CI                 per-generator seed spread and bootstrap intervals (runs/logo_ci_final.json)
  vd1, va, vn, v1    LOGO of v1, the augmentation-only model, the no-augmentation model and the first system (one seed, 15 generators)
  E / SP / SEL       system split, 3 seeds (runs/system2_eval_final.json): fusion mean (+ std), nested-CV-selected fusion
  SPv1, R2v1         the same for v1 (runs/archive_v1/system2_eval_noise.json)
  R2, logo_r2        new-source test2 false-positive rate of the deployed fusion: split (3-seed mean), LOGO (48-fold mean); keys SRC8
  r2a, r2n           the same rate for the augmentation-only and no-augmentation models on the first three sources (none seen)
  LSOO, LSOO_v1      leave-one-real-source-out, deployed recipe over 8 sources / v1 recipe over 3 (one seed each)
  EXT, EXT_logo      GenVidBench external recall (split 3-seed mean / LOGO mean);  CAL calibration;  RETU in-use retrieval
  rob, adv, abl, abl_llm, rep, rep3, vlm, lp, ft, fs, sc       stage-3 evaluations of the deployed model (None until run)
  faith, faith3      hand-labelled report faithfulness: development set (v1 reports, in-sample for rules 5-6) / held-out set
  rep4, faith4       third report sample, held-out for the revised rules (faith4["held_out_frozen_rules"] = the frozen-rule result)
  scan, advd, vlm3   whole-video scan, purification defence (naive / adaptive attack), Qwen3-VL-4B evaluation
  prod, prodp        production candidates trained on all generators ("base" / "real" = + real-footage augmentation) and their
                     re-encoding probes; lp_s1r = probe of the system-split model with real-footage augmentation
  rob1, robA, rob3   earlier robustness runs (first system / aug-only / v1)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("runs"); J = lambda n: json.load(open(R / n))
Jo = lambda n: J(n) if (R / n).exists() else None
Q = ("auc", "tpr", "tnr", "bal_acc", "ece")
SRC = ("pexels", "hmdb51", "ssv2", "all")                                                    # the first three new sources
SRC8 = ("pexels", "mixkit", "davis", "ssv2", "dashcam", "hmdb51", "charades", "epic", "all")  # ordered by difficulty
NAMES = {"pexels": "Pexels", "mixkit": "Mixkit", "davis": "DAVIS", "ssv2": "SSv2", "dashcam": "Dashcam", "hmdb51": "HMDB51",
         "charades": "Charades", "epic": "EPIC", "all": "All"}


def macro(res, k):
    return {q: float(np.mean([res[g][k][q] for g in res])) for q in Q}


def _seed_mean(runs):
    """Average a list of LOGO result dicts (same generators / keys) field by field."""
    out = {}
    for g in runs[0]:
        out[g] = {}
        for k, v in runs[0][g].items():
            if isinstance(v, dict) and all(isinstance(x, (int, float)) for x in v.values()):
                out[g][k] = {q: float(np.mean([r[g][k][q] for r in runs])) for q in v}
            elif k in ("real2_fpr", "ext_tpr"):
                out[g][k] = {m: {s: float(np.mean([r[g][k][m][s] for r in runs])) for s in v[m]} for m in v}
            else:
                out[g][k] = v
    return out


v2 = _seed_mean([J(f"logo2_results_final_seed{s}.json") for s in (0, 1, 2)])
vd1, v1, va, vn = J("logo2_results_v1.json"), J("logo_results.json"), J("logo2_results_aug.json"), J("logo2_results_noaug.json")
CI = J("logo_ci_final.json")
LG = macro(v2, "fusion_all"); LG_std = CI["macro_bal_acc_std"]
logo_r2 = {s: float(np.mean([v2[g]["real2_fpr"]["fusion_deployed"][s] for g in v2])) for s in SRC8}
EXT_logo = {k: float(np.mean([v2[g]["ext_tpr"]["fusion_all"][k] for g in v2])) for k in v2["Latte"]["ext_tpr"]["fusion_all"]}


def _split(E):
    S = [k for k in E if k.isdigit()]
    mean = lambda k: {q: float(np.mean([E[s][k][q] for s in S])) for q in Q}
    sp = {**mean("fusion_all"), "std": float(np.std([E[s]["fusion_all"]["bal_acc"] for s in S]))}
    r2 = {s: float(np.mean([E[k]["real2_fpr"]["fusion_deployed"][s] for k in S])) for s in E[S[0]]["real2_fpr"]["fusion_deployed"]}
    return S, mean, sp, r2


E = J("system2_eval_final.json"); SEEDS, sp_tool, SP, R2 = _split(E)
SEL = sp_tool("fusion_selected")
EXT = {g: float(np.mean([E[s]["ext_tpr"]["fusion_all"][g] for s in SEEDS])) for g in E["0"]["ext_tpr"]["fusion_all"]}
_, _, SPv1, R2v1 = _split(J("archive_v1/system2_eval_noise.json"))

_man = pd.read_csv("data/manifest/synthetic.csv")
PER_GEN = {}                                                                                  # split fake recall per held-out generator
for s in SEEDS:
    z = np.load(R / f"system2_scores_final_seed{s}.npz"); g = _man.generator.values[z["held"]]
    for x in ("Sora2", "Veo3", "Latte", "Wan2"): PER_GEN.setdefault(x, []).append(float((z["S_fusion_all"][g == x] >= 0.5).mean()))
PER_GEN = {x: float(np.mean(v)) for x, v in PER_GEN.items()}

_sc = pd.read_csv(R / "real2_scores.csv")
_sc = _sc[_sc.path.map(_man[_man.source_dataset.isin(SRC[:3])].set_index("path").split) == "test2"]
r2a = {s: float((g.p_aug >= 0.5).mean()) for s, g in _sc.groupby("source")}; r2a_all = float((_sc.p_aug >= 0.5).mean()); r2a["all"] = r2a_all
r2n = {s: float((g.p_noaug >= 0.5).mean()) for s, g in _sc.groupby("source")}; r2n_all = float((_sc.p_noaug >= 0.5).mean()); r2n["all"] = r2n_all

LSOO = {NAMES[k]: J(f"system2_eval_lsoo_{k}.json")["0"]["real2_fpr"]["fusion_deployed"] for k in SRC8[:-1]}
LSOO_split = {NAMES[k]: J(f"system2_eval_lsoo_{k}.json")["0"]["fusion_all"]["bal_acc"] for k in SRC8[:-1]}
LSOO_v1 = {n: J(f"system2_eval_lsoo_{k}_v1.json")["0"]["real2_fpr"]["fusion_deployed"] for n, k in (("Pexels", "pexels"), ("HMDB51", "hmdb51"), ("SSv2", "ssv2"))}
CAL, RETU, sc = J("calibration_eval.json"), J("retrieval_inuse.json"), J("shortcut_checks.json")

rob1 = J("robustness.json"); _r3 = J("archive_v1/robustness3.json"); rob3, robA, robR = _r3["noise"], _r3["aug"], _r3["real2"]
_r4 = Jo("robustness4.json"); rob, rob_v1 = (_r4["final"], _r4["v1"]) if _r4 else (None, None)
abl, abl_llm = Jo("ablation2_final_full.json"), Jo("ablation2_final_llm.json")
rep, rep3, faith, faith3 = Jo("report_eval2.json"), Jo("report_eval_reports3.json"), Jo("faithfulness_eval.json"), Jo("faithfulness_eval_reports3.json")
vlm, lp, ret = Jo("vlm_eval.json"), Jo("latte_probe.json"), J("retrieval.json")
adv, ft, fs = Jo("adversarial.json"), Jo("finetune_clip.json"), Jo("faceswap_check.json")
rep4, faith4 = Jo("report_eval_reports4.json"), Jo("faithfulness_eval_reports4.json")
scan, advd, vlm3 = Jo("scan_eval.json"), Jo("adversarial_defense.json"), Jo("vlm_eval_qwen3vl.json")
prod = {k: (Jo(f"system2_eval_prod_{k}.json") or {}).get("0") for k in ("base", "real")}
prodp = {k: Jo(f"latte_probe_prod_{k}.json") for k in ("base", "real")}; lp_s1r = Jo("latte_probe_s1_real.json")

if abl_llm:
    _a = abl_llm
    RQ2 = (f"on the 200-clip subset the LLM agent reaches {100 * _a['full_agent']['bal_acc']:.1f} % balanced accuracy with {_a['full_agent']['mean_calls']:.1f} tool calls "
           f"and {_a['full_agent']['wall_s_per_video']:.2f} s per clip, against {100 * _a['scripted_agent']['bal_acc']:.1f} % with {_a['scripted_agent']['mean_calls']:.1f} calls "
           f"and {_a['scripted_agent']['wall_s_per_video']:.2f} s for the scripted rules, and {100 * _a['tools_only_2win']['bal_acc']:.1f} % with "
           f"{_a['tools_only_2win']['mean_calls']:.1f} calls for run-all.")

# Stage 7-9, one seed (seed 0) of the four-generator split. "base4" is the matched baseline: the v1.0 recipe retrained on the current
# data (which adds the fourth real batch); "style" adds style augmentation, "sr" style + re-encoded real copies, "adv" PGD copies;
# "final" is v1.0's seed 0. aug_latte: Latte recall; aug_lsoo: false-positive rate on each source when left out of training.
AUG = ("final", "base4", "style", "sr", "adv")
augs = {k: J(f"system2_eval_{k}.json")["0"] for k in AUG}
aug_latte = {}
for _k in AUG:
    _z = np.load(R / f"system2_scores_{_k}_seed0.npz")
    aug_latte[_k] = float((_z["S_fusion_all"][_man.generator.values[_z["held"]] == "Latte"] >= 0.5).mean())
aug_lsoo = {k: {s: J(f"system2_eval_{p}lsoo_{s}.json")["0"]["real2_fpr"]["fusion_deployed"][s] for s in ("pexels", "mixkit", "davis", "ssv2")}
            for k, p in (("final", ""), ("base4", "base4_"), ("style", "style_"), ("sr", "sr_"))}
lp_aug = {"final": lp, "style": Jo("latte_probe_style.json"), "sr": Jo("latte_probe_sr.json")}
adv_t, frame, rep5 = Jo("adversarial_advtrained.json"), Jo("framing_probe.json"), Jo("report_eval_reports5.json")
rob_style, cal_style = Jo("robustness_style.json"), Jo("calibration_eval_style_lsoo.json")
