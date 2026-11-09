"""Leave-one-generator-out (LOGO) evaluation over all 15 generators.

For each held-out generator g: tools train on every other generator (pool = fakes outside g, excluding the
seen-test split; reals from the train split). Fusion + calibration are fitted on INNER leave-generator-out
scores (4 groups) so the 0.5 threshold reflects behaviour on unseen generators. g's fakes are scored against
the held-out test-split reals. Nothing from g or the test reals is used for fitting, early stopping or thresholds.
"""
import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lightgbm as lgb, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from deepfake.eval.metrics import summary
from deepfake.tools import temporal_head

df = pd.read_csv("data/manifest/synthetic.csv")
ch = [np.load(f, allow_pickle=True) for f in sorted(Path("data/features/ViT-L-14").glob("chunk_*.npz"))]
cat = lambda k: np.concatenate([c[k] for c in ch])
assert (cat("video_id") == df.video_id.values).all()
E = cat("emb").astype(np.float32); E /= np.linalg.norm(E, axis=-1, keepdims=True) + 1e-8
sim = (E[:, 1:] * E[:, :-1]).sum(-1)
X = dict(clip_univfd=E.mean(1),
         synth_video=np.concatenate([E.mean(1), E.std(1), sim.mean(1, keepdims=True), sim.std(1, keepdims=True), sim.min(1, keepdims=True)], 1),
         temporal=cat("temporal"), frequency=cat("freq"))
TOOLS = list(X) + ["temporal_head"]
y = df.label.values.astype(int); gen = df.generator.values; sp = df.split.values
real_test = np.where((y == 0) & (sp == "test"))[0]
real_pool = np.where((y == 0) & (sp == "train"))[0]
fake_pool_all = np.where((y == 1) & (sp != "test"))[0]
GENS = sorted(set(gen[y == 1]))
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))


def fit_predict(name, tr, pr):
    if name == "temporal_head":
        return temporal_head.fit_predict(E, y, tr, pr)
    if name == "synth_video":
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.3, reg_lambda=5, class_weight="balanced", verbose=-1, random_state=0)
    else:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5 if name == "clip_univfd" else 1.0, max_iter=3000, class_weight="balanced"))
    return m.fit(X[name][tr], y[tr]).predict_proba(X[name][pr])[:, 1]


results, t0 = {}, time.time()
for g in GENS:
    fk = fake_pool_all[gen[fake_pool_all] != g]
    tr = np.concatenate([fk, real_pool]); held = np.concatenate([np.where(gen == g)[0], real_test])
    # inner leave-generator-out scores on the training pool
    others = sorted(set(gen[fk])); grp = {o: i % 4 for i, o in enumerate(others)}
    fold = np.array([grp[gen[i]] if y[i] == 1 else np.random.default_rng(int(i)).integers(0, 4) for i in tr])
    oof = {n: np.zeros(len(tr)) for n in TOOLS}
    for k in range(4):
        for n in TOOLS:
            oof[n][fold == k] = fit_predict(n, tr[fold != k], tr[fold == k])
    w = np.where(y[tr] == 1, 0.5 / (y[tr] == 1).mean(), 0.5 / (y[tr] == 0).mean())
    fus = LogisticRegression(C=1.0, max_iter=1000).fit(np.stack([logit(oof[n]) for n in TOOLS], 1), y[tr], sample_weight=w)
    S = {n: fit_predict(n, tr, held) for n in TOOLS}
    S["fusion"] = fus.predict_proba(np.stack([logit(S[n]) for n in TOOLS], 1))[:, 1]
    results[g] = {n: summary(y[held], s) for n, s in S.items()}
    results[g]["fusion_weights"] = dict(zip(TOOLS, fus.coef_[0].round(3).tolist()))
    r = results[g]["fusion"]
    print(f"{g:13s} fusion AUC {r['auc']:.3f} TPR {r['tpr']:.3f} TNR {r['tnr']:.3f} bal {r['bal_acc']:.3f} | "
          f"best tool AUC {max(results[g][n]['auc'] for n in TOOLS):.3f} | {time.time()-t0:.0f}s", flush=True)
    Path("runs/logo_results.json").write_text(json.dumps(results, indent=1))

print("\nMEAN over generators (macro):")
for n in TOOLS + ["fusion"]:
    m = {k: np.mean([results[g][n][k] for g in GENS]) for k in ("auc", "tpr", "tnr", "bal_acc", "ece")}
    print(f"  {n:14s} AUC {m['auc']:.3f}  TPR {m['tpr']:.3f}  TNR {m['tnr']:.3f}  bal.acc {m['bal_acc']:.3f}  ECE {m['ece']:.3f}")
