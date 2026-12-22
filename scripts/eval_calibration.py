"""Per-domain calibration experiment (README §6.10): does a small sample of known-real clips from a new domain fix the false alarms?

For each real source s, the leave-one-source-out model (trained without s; runs/system2_scores_lsoo_<s>_seed0.npz) plays the
detector meeting an unfamiliar domain. k real clips are drawn at random from s's held-out half and used to set a split-conformal
threshold (deepfake.calibrate, target false-positive rate alpha); the false-positive rate is then measured on the remaining
held-out clips of s, and the fake recall on the held-out generators (Sora 2, Veo 3, Latte, Wan 2) with that same threshold.
Repeated over 200 random draws per (s, k). The default threshold (0.5) is the uncalibrated baseline.

  python scripts/eval_calibration.py                 -> runs/calibration_eval.json
  python scripts/eval_calibration.py style_lsoo      -> runs/calibration_eval_style_lsoo.json (LSOO models of another recipe)

warn_draws is the share of draws in which `deepfake calibrate` would warn that recall collapsed (expected recall < RECALL_WARN).
With the default prefix, the 1,000 FaceForensics++ YouTube originals (runs/ffpp_scores.csv, scored by the deployed model, which
never saw them) are added as a ninth unseen domain, with the deployed model's own held-out fakes as the fakes.
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd

from deepfake.calibrate import RECALL_WARN, conformal_threshold, logit

KS, ALPHA, DRAWS = (10, 20, 50, 100), 0.05, 200


def evaluate(reals, fakes):
    res = {"n_heldout_reals": int(len(reals)), "fpr_default": float((reals >= 0.5).mean()), "tpr_default": float((fakes >= 0.5).mean())}
    rng = np.random.default_rng(0)
    for k in KS:
        if k >= len(reals) - 5: continue
        fpr, tpr, inf = [], [], 0
        for _ in range(DRAWS):
            perm = rng.permutation(len(reals)); cal, test = reals[perm[:k]], reals[perm[k:]]
            t = conformal_threshold(cal, ALPHA)
            if not np.isfinite(t): inf += 1
            fpr.append(float((logit(test) > t).mean())); tpr.append(float((logit(fakes) > t).mean()))
        res[f"k{k}"] = {"fpr_mean": float(np.mean(fpr)), "fpr_p90": float(np.quantile(fpr, 0.9)), "tpr_mean": float(np.mean(tpr)),
                        "tpr_p10": float(np.quantile(tpr, 0.1)), "never_flag_draws": inf,
                        "warn_draws": float(np.mean(np.array(tpr) < RECALL_WARN))}
    print({k: (round(v["fpr_mean"], 3), round(v["tpr_mean"], 3), v["warn_draws"]) if isinstance(v, dict) else round(v, 3) for k, v in res.items()}, flush=True)
    return res


if __name__ == "__main__":
    man = pd.read_csv("data/manifest/synthetic.csv"); src, y = man.source_dataset.values, man.label.values; out = {}
    PRE = sys.argv[1] if len(sys.argv) > 1 else "lsoo"
    for f in sorted(Path("runs").glob(f"system2_scores_{PRE}_*_seed0.npz")):
        s = f.stem[len(f"system2_scores_{PRE}_"):-len("_seed0")]; z = np.load(f)
        ex, pe = z["extra"], z["E_fusion_all"]; held, ph = z["held"], z["S_fusion_all"]
        reals = pe[(src[ex] == s) & (y[ex] == 0)]; fakes = ph[y[held] == 1]
        if len(reals) < 20: continue
        print(s, end=" "); out[s] = evaluate(reals, fakes)
    ff = Path("runs/ffpp_scores.csv")
    if PRE == "lsoo" and ff.exists():
        z = np.load("runs/system2_scores_final_seed0.npz"); fakes = z["S_fusion_deployed"][y[z["held"]] == 1]
        f = pd.read_csv(ff); print("ffpp_youtube", end=" "); out["ffpp_youtube"] = evaluate(f.p[f.variant == "original"].to_numpy(), fakes)
    Path("runs/calibration_eval.json" if PRE == "lsoo" else f"runs/calibration_eval_{PRE}.json").write_text(json.dumps({"alpha": ALPHA, "draws": DRAWS, "sources": out}, indent=1))
