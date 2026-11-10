"""Per-generator uncertainty for leave-one-generator-out (README §6.1): seed spread and bootstrap intervals.

Reads runs/logo2_scores<TAG>_seed<S>.npz (written by `LOGO_SEED=S TAG=... python scripts/system2.py logo`), one file per training
seed. For each held-out generator: balanced accuracy and AUC per seed (mean +/- std over seeds), and a 95 % bootstrap interval of
the seed-averaged probability's balanced accuracy (2,000 resamples of fakes and reals separately). Macro averages likewise.

  python scripts/logo_ci.py [TAG]   -> runs/logo_ci<TAG>.json
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score


def bal(y, p): return 0.5 * ((p[y == 1] >= 0.5).mean() + (p[y == 0] < 0.5).mean())


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else ""; files = sorted(Path("runs").glob(f"logo2_scores{tag}_seed*.npz"))
    assert files, f"no runs/logo2_scores{tag}_seed*.npz"
    y = pd.read_csv("data/manifest/synthetic.csv").label.values; Z = [np.load(f) for f in files]
    gens = sorted({k[5:] for k in Z[0].files if k.startswith("held_")}); rng = np.random.default_rng(0); out = {"seeds": len(Z), "generators": {}}
    for g in gens:
        held = Z[0][f"held_{g}"]; yy = y[held]; P = np.stack([z[f"p_{g}"] for z in Z if f"p_{g}" in z.files])
        ba = [bal(yy, p) for p in P]; au = [roc_auc_score(yy, p) for p in P]; pm = P.mean(0)
        fi, ri = np.where(yy == 1)[0], np.where(yy == 0)[0]
        boot = [bal(yy[np.r_[a, b]], pm[np.r_[a, b]]) for a, b in ((rng.choice(fi, len(fi)), rng.choice(ri, len(ri))) for _ in range(2000))]
        out["generators"][g] = {"bal_acc_mean": float(np.mean(ba)), "bal_acc_std": float(np.std(ba)), "auc_mean": float(np.mean(au)),
                                "bal_acc_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))], "n_fake": int(len(fi)), "n_real": int(len(ri))}
        print(f"{g:14s} bal {np.mean(ba) * 100:5.1f} ± {np.std(ba) * 100:.1f}  95% CI [{out['generators'][g]['bal_acc_ci95'][0] * 100:.1f}, {out['generators'][g]['bal_acc_ci95'][1] * 100:.1f}]  AUC {np.mean(au):.3f}", flush=True)
    per_seed = [np.mean([bal(y[Z[0][f'held_{g}']], z[f'p_{g}']) for g in gens]) for z in Z]
    out["macro_bal_acc_mean"], out["macro_bal_acc_std"] = float(np.mean(per_seed)), float(np.std(per_seed))
    out["macro_auc_mean"] = float(np.mean([out["generators"][g]["auc_mean"] for g in gens]))
    print(f"macro bal.acc {out['macro_bal_acc_mean'] * 100:.1f} ± {out['macro_bal_acc_std'] * 100:.2f} over {len(Z)} seeds")
    Path(f"runs/logo_ci{tag}.json").write_text(json.dumps(out, indent=1))
