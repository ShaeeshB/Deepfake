"""Train the deployed system and evaluate tools-only fusion on the held-out system split (3 seeds).

Held-out generators H never touch tools, fusion or case memory; they are scored against test-split reals.
"""
import itertools, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib, lightgbm as lgb, numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from deepfake.eval.metrics import bootstrap_ci, summary
from deepfake.tools import temporal_head
from deepfake.tools.suite import ALL_TOOLS, BASE, OPTIONAL, fusion_key, logit

HELD = ["Sora2", "Veo3", "Latte", "Wan2"]
df = pd.read_csv("data/manifest/synthetic.csv")
ch = [np.load(f, allow_pickle=True) for f in sorted(Path("data/features/ViT-L-14").glob("chunk_*.npz"))]
cat = lambda k: np.concatenate([c[k] for c in ch])
assert (cat("video_id") == df.video_id.values).all()
E = cat("emb").astype(np.float32); E /= np.linalg.norm(E, axis=-1, keepdims=True) + 1e-8
sim = (E[:, 1:] * E[:, :-1]).sum(-1)
X = dict(clip_univfd=E.mean(1),
         synth_video=np.concatenate([E.mean(1), E.std(1), sim.mean(1, keepdims=True), sim.std(1, keepdims=True), sim.min(1, keepdims=True)], 1),
         temporal=cat("temporal"), frequency=cat("freq"))
y = df.label.values.astype(int); gen = df.generator.values; sp = df.split.values
real_test = np.where((y == 0) & (sp == "test"))[0]
pool = np.concatenate([np.where((y == 1) & (sp != "test") & ~np.isin(gen, HELD))[0], np.where((y == 0) & (sp == "train"))[0]])
held = np.concatenate([np.where(np.isin(gen, HELD))[0], real_test])
Em = E.mean(1); Em /= np.linalg.norm(Em, axis=1, keepdims=True) + 1e-8


def fit_one(name, tr, seed):
    if name == "temporal_head": return None
    if name == "synth_video":
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.3,
                               reg_lambda=5, class_weight="balanced", verbose=-1, random_state=seed)
    else:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5 if name == "clip_univfd" else 1.0, max_iter=3000, class_weight="balanced"))
    return m.fit(X[name][tr], y[tr])


def predict(name, model, tr, pr, seed):
    if name == "temporal_head": return temporal_head.fit_predict(E, y, tr, pr, seed=seed)
    return model.predict_proba(X[name][pr])[:, 1]


def cm_sim(mem_idx, q_idx):
    return (Em[q_idx] @ Em[mem_idx].T).max(1)


def run(seed):
    others = sorted(set(gen[pool][y[pool] == 1])); grp = {o: i % 4 for i, o in enumerate(others)}
    fold = np.array([grp[gen[i]] if y[i] == 1 else np.random.default_rng(int(i)).integers(0, 4) for i in pool])
    oof = {n: np.zeros(len(pool)) for n in ALL_TOOLS}; oof_cm = np.zeros(len(pool))
    for k in range(4):
        trk, prk = pool[fold != k], pool[fold == k]
        for n in ALL_TOOLS: oof[n][fold == k] = predict(n, fit_one(n, trk, seed), trk, prk, seed)
        oof_cm[fold == k] = cm_sim(trk[y[trk] == 1], prk)
    w = np.where(y[pool] == 1, 0.5 / (y[pool] == 1).mean(), 0.5 / (y[pool] == 0).mean())
    fusion = {}
    for r in range(len(OPTIONAL) + 1):
        for opt in itertools.combinations(OPTIONAL, r):
            tools = BASE + opt
            F = np.stack([logit(oof[t]) for t in sorted(tools)], 1)
            fusion[fusion_key(tools)] = LogisticRegression(C=1.0, max_iter=1000).fit(F, y[pool], sample_weight=w)
            fusion[fusion_key(tools, True)] = LogisticRegression(C=1.0, max_iter=1000).fit(np.c_[F, oof_cm], y[pool], sample_weight=w)
    models = {n: fit_one(n, pool, seed) for n in ALL_TOOLS}
    S = {n: predict(n, models[n], pool, held, seed) for n in ALL_TOOLS if n != "temporal_head"}
    S["temporal_head"], head = temporal_head.fit_predict(E, y, pool, held, seed=seed, return_model=True)
    return models, fusion, S, head


if __name__ == "__main__":
    out, t0 = {}, time.time()
    for seed in (0, 1, 2):
        models, fusion, S, head = run(seed)
        yh = y[held]; res = {}
        for n in ALL_TOOLS: res[n] = summary(yh, S[n])
        for key, sub in (("fusion_cheap", BASE), ("fusion_full", ALL_TOOLS)):
            F = np.stack([logit(S[t]) for t in sorted(sub)], 1); p = fusion[fusion_key(sub)].predict_proba(F)[:, 1]
            res[key] = summary(yh, p); res[key]["auc_ci"] = bootstrap_ci(yh, p)
            if seed == 0: S[key] = p
        cmq = cm_sim(np.where((y == 1) & np.isin(np.arange(len(y)), pool))[0], held)
        F = np.c_[np.stack([logit(S[t]) for t in sorted(ALL_TOOLS)], 1), cmq]
        p = fusion[fusion_key(ALL_TOOLS, True)].predict_proba(F)[:, 1]; res["fusion_full_cm"] = summary(yh, p)
        out[seed] = res
        print(f"seed {seed} ({time.time()-t0:.0f}s): " + "  ".join(f"{k} AUC {res[k]['auc']:.3f} bal {res[k]['bal_acc']:.3f}" for k in ("synth_video", "temporal_head", "fusion_cheap", "fusion_full", "fusion_full_cm")), flush=True)
        if seed == 0:
            joblib.dump(dict(models={k: v for k, v in models.items() if v is not None}, fusion=fusion,
                             meta=dict(version="synth-" + time.strftime("%Y%m%d"), held_out=HELD, pool_size=int(len(pool))),
                             case_memory=Em[pool[y[pool] == 1]].astype(np.float32),
                             head_state={k: v.cpu() for k, v in head.state_dict().items()}), "models/system.joblib")
            np.savez("runs/system_cache.npz", held=held, **{f"S_{k}": v for k, v in S.items()})
    Path("runs/system_eval.json").write_text(json.dumps(out, indent=1))
    keys = ["synth_video", "clip_univfd", "temporal_head", "temporal", "frequency", "fusion_cheap", "fusion_full", "fusion_full_cm"]
    print("\nmean ± std over 3 seeds (held-out generators Sora2/Veo3/Latte/Wan2 vs test reals)")
    for k in keys:
        a = [out[s][k]["auc"] for s in out]; b = [out[s][k]["bal_acc"] for s in out]
        print(f"  {k:15s} AUC {np.mean(a):.3f}±{np.std(a):.3f}  bal.acc {np.mean(b):.3f}±{np.std(b):.3f}")
