"""Randomised purification as a defence (README 6.12): what it costs on clean clips, and what it buys against the attack of
scripts/adversarial.py and against an ADAPTIVE attack that knows the defence.

Defence: deepfake.tools.purify, K = 4 random copies per window, tool logits averaged (deepfake analyze --purify 4).
  clean      held-out fakes (Sora 2, Veo 3, Latte, Wan 2) and GenVideo test + new-source test2 reals: undefended vs defended
  naive      PGD against the undefended model (as in adversarial.py), then scored by the defended model (the attacker ignores the defence)
  adaptive   PGD with expectation over transformation: every step averages the gradient over M = 2 random purifications, JPEG with a
             straight-through gradient (BPDA); scored by the defended model with fresh random transforms
Attacked frames are fed directly to the tools (the strongest setting of adversarial.py). Seeds: clip sample 5 (as adversarial.py), clean 9.

  python scripts/adversarial_defense.py [N_PER_GEN=5] [N_CLEAN=300]   -> runs/adversarial_defense.json, runs/adversarial_defense_scores.csv
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch

from deepfake.ingest.normalize import load_frames
from deepfake.tools.purify import params, purify_frames, purify_torch
from deepfake.tools.suite2 import Suite2, frame_features
from deepfake.tools.system2 import ALL
from scripts.adversarial import DEV, EPS, STEPS, Surrogate, fused, pgd

K, M = 4, 2


def fused_def(suite, fr, rng):
    f = dict(variants=[frame_features(purify_frames(fr, params(rng)), 16, 0.0) for _ in range(K)])
    return suite.fuse({t: [suite.score(t, f)] for t in ALL})


def eot_pgd(sur, fr, eps, direction, rng):
    x0 = torch.from_numpy(fr).to(DEV).permute(0, 3, 1, 2).float() / 255
    if eps == 0: return fr
    x = (x0 + torch.empty_like(x0).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(STEPS):
        g = torch.zeros_like(x)
        for _ in range(M):
            xr = x.detach().requires_grad_(True); xp = purify_torch(xr, params(rng))
            gp, _ = sur.grad(xp.detach(), direction); torch.autograd.backward(xp, gp); g += xr.grad
        x = (x + (eps / 4) * g.sign()).clamp(x0 - eps, x0 + eps).clamp(0, 1)
    return (x.permute(0, 2, 3, 1) * 255).round().clamp(0, 255).byte().cpu().numpy()


def rates(R, col):
    return {k: float((g[col] >= 0.5).mean()) for k, g in R.groupby("eps_255")}


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5; n_clean = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    df = pd.read_csv("data/manifest/synthetic.csv"); suite = Suite2(); rng_t = np.random.default_rng(123); out = {}

    # ---- clean cost
    r = np.random.default_rng(9)
    fk = r.choice(np.where(df.generator.isin(["Sora2", "Veo3", "Latte", "Wan2"]))[0], n_clean // 2, replace=False)
    rl = r.choice(np.where((df.label == 0) & df.split.isin(["test", "test2"]))[0], n_clean // 2, replace=False)
    rows = []
    for i in np.concatenate([fk, rl]):
        fr, nf = load_frames(df.path.iloc[i], 0.0)
        if nf == 0: continue
        rows.append(dict(label=int(df.label.iloc[i]), source=df.source_dataset.iloc[i], p=fused(suite, fr)[0], p_def=fused_def(suite, fr, rng_t)))
    C = pd.DataFrame(rows)
    for col, name in (("p", "undefended"), ("p_def", "defended")):
        tpr = float((C[C.label == 1][col] >= .5).mean()); tnr = float((C[C.label == 0][col] < .5).mean())
        out.setdefault("clean", {})[name] = dict(n=len(C), tpr=tpr, tnr=tnr, bal_acc=(tpr + tnr) / 2)
    print("clean", json.dumps(out["clean"]), flush=True)

    # ---- attacks
    r5 = np.random.default_rng(5)
    fakes = np.concatenate([r5.choice(np.where(df.generator.values == g)[0], n, replace=False) for g in ("Sora2", "Veo3", "Latte", "Wan2")])
    reals = r5.choice(np.where((df.label.values == 0) & (df.split.values == "test"))[0], 2 * n, replace=False)
    sur = Surrogate(suite); rows = []
    for kind, idx, direction in (("fake", fakes, -1), ("real", reals, +1)):
        for k, i in enumerate(idx):
            fr, _ = load_frames(df.path.iloc[i], 0.0)
            for eps in EPS:
                adv = pgd(sur, fr, eps, direction); ada = eot_pgd(sur, fr, eps, direction, rng_t)
                rows.append(dict(kind=kind, idx=int(i), eps_255=round(eps * 255), naive_undef=fused(suite, adv)[0], naive_def=fused_def(suite, adv, rng_t),
                                 adaptive_def=fused_def(suite, ada, rng_t)))
            print(kind, k, " ".join(f"{r_['eps_255']}:{r_['naive_undef']:.2f}/{r_['naive_def']:.2f}/{r_['adaptive_def']:.2f}" for r_ in rows[-len(EPS):]), flush=True)
    R = pd.DataFrame(rows); R.to_csv("runs/adversarial_defense_scores.csv", index=False)
    for kind, g in R.groupby("kind"):
        out[kind] = {c: rates(g, c) for c in ("naive_undef", "naive_def", "adaptive_def")}; out[kind]["n"] = int(g.idx.nunique())
    out["note"] = "values are the share flagged fake (>= 0.5) per attack strength eps (of 255); for fakes higher is better, for reals lower is better"
    Path("runs/adversarial_defense.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
