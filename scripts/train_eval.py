"""Train the tool heads on the train split, fit calibrated fusion on val, evaluate on test + unseen generators.

Tools are trained ONLY on the train split; fusion + calibration use ONLY the val split; test and
unseen_test are never touched until the final report. Unseen-generator fakes are scored against the
held-out test-split reals (all reals come from GenVideo).
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lightgbm as lgb, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from deepfake.eval.metrics import bootstrap_ci, summary

FEAT = Path("data/features/ViT-L-14")
df = pd.read_csv("data/manifest/synthetic.csv")
ch = [np.load(f, allow_pickle=True) for f in sorted(FEAT.glob("chunk_*.npz"))]
cat = lambda k: np.concatenate([c[k] for c in ch])
assert (cat("video_id") == df.video_id.values).all(), "feature/manifest order mismatch"
emb = cat("emb").astype(np.float32); emb /= np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-8
temporal, freq = cat("temporal"), cat("freq")
sim = (emb[:, 1:] * emb[:, :-1]).sum(-1)
clip_stats = np.concatenate([emb.mean(1), emb.std(1), sim.mean(1, keepdims=True), sim.std(1, keepdims=True), sim.min(1, keepdims=True)], 1)
X = dict(clip_univfd=emb.mean(1), synth_video=clip_stats, temporal=temporal, frequency=freq)
y = df.label.values; sp = df.split.values
tr, va, te, un = (sp == s for s in ("train", "val", "test", "unseen_test"))
real_te = te & (y == 0)

def fit(name, tr=tr, va=va):
    if name == "synth_video":
        m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=15, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.3, reg_lambda=5, verbose=-1, random_state=0)
        m.fit(X[name][tr], y[tr], eval_set=[(X[name][va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
    else:
        C = 0.5 if name == "clip_univfd" else 1.0
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)); m.fit(X[name][tr], y[tr])
    return m

models = {n: fit(n) for n in X}
S = {n: models[n].predict_proba(X[n])[:, 1] for n in X}

# Leave-one-generator-out out-of-fold scores on train: each fake generator (and a random 1/K of the reals)
# is scored by tools that never saw it. Fusion and its calibration are fitted on these, so the 0.5 threshold
# reflects behaviour on UNSEEN generators. val is only used for early stopping. test/unseen are untouched.
gens = sorted(set(df.generator[tr & (y == 1)]))
fold = np.full(len(df), -1)
for k, g in enumerate(gens): fold[tr & (df.generator.values == g)] = k
rr = np.where(tr & (y == 0))[0]; fold[rr] = np.random.default_rng(0).integers(0, len(gens), len(rr))
OOF = {n: np.zeros(len(df)) for n in X}
for k in range(len(gens)):
    trk = tr & (fold != k)
    for n in X: OOF[n][fold == k] = fit(n, trk, va).predict_proba(X[n][fold == k])[:, 1]
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
F = np.stack([logit(S[n]) for n in X], 1)
Foof = np.stack([logit(OOF[n]) for n in X], 1)
w = np.where(y[tr] == 1, 0.5 / (y[tr] == 1).mean(), 0.5 / (y[tr] == 0).mean())   # balance classes
fus = LogisticRegression(C=1.0, max_iter=1000).fit(Foof[tr], y[tr], sample_weight=w)
S["fusion"] = fus.predict_proba(F)[:, 1]

res = {}
for name, s in S.items():
    r = {"test_seen": summary(y[te], s[te])}
    r["test_seen"]["auc_ci"] = bootstrap_ci(y[te], s[te])
    for g in sorted(set(df.generator[un])):
        m = un & (df.generator.values == g); idx = np.where(m | real_te)[0]
        r[f"unseen:{g}"] = summary(y[idx], s[idx])
    idx = np.where(un | real_te)[0]
    r["unseen_all"] = summary(y[idx], s[idx]); r["unseen_all"]["auc_ci"] = bootstrap_ci(y[idx], s[idx])
    res[name] = r
res["fusion_weights"] = dict(zip(X, fus.coef_[0].round(3).tolist()))
Path("runs").mkdir(exist_ok=True); Path("runs/results.json").write_text(json.dumps(res, indent=1))

print(f"{'tool':14s} {'seen AUC':>9s} {'seen acc':>9s} {'unseen AUC':>11s} {'unseen TPR':>11s} {'TNR':>6s} {'ECE':>6s}")
for n in S:
    a, b = res[n]["test_seen"], res[n]["unseen_all"]
    print(f"{n:14s} {a['auc']:9.3f} {a['acc']:9.3f} {b['auc']:11.3f} {b['tpr']:11.3f} {b['tnr']:6.3f} {b['ece']:6.3f}")
print("fusion weights", res["fusion_weights"])
for g in sorted(set(df.generator[un])):
    print(f"  {g:13s} fusion AUC {res['fusion'][f'unseen:{g}']['auc']:.3f}  TPR@0.5 {res['fusion'][f'unseen:{g}']['tpr']:.3f}")
