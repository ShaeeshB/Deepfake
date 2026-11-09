"""VLM inspector as a weak standalone signal: does its anomaly count separate fake from real? (evidence only; not fused)"""
import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

from deepfake.eval.metrics import bootstrap_ci
from deepfake.ingest.normalize import load_frames
from deepfake.vlm.inspector import inspect

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
df = pd.read_csv("data/manifest/synthetic.csv"); idx = np.load("runs/ablation_idx.npy")
rng = np.random.default_rng(5); y_all = df.label.values[idx]
sel = np.concatenate([rng.choice(idx[y_all == 1], N // 2, replace=False), rng.choice(idx[y_all == 0], N - N // 2, replace=False)])
rows, t0 = [], time.time()
for n, i in enumerate(sel):
    fr, k = load_frames(df.path.iloc[i]); r = inspect(fr, 1)
    rows.append(dict(i=int(i), label=int(df.label.values[i]), generator=df.generator.values[i], score=r.score, n_obs=len(r.evidence), obs=[e.detail for e in r.evidence], runtime_s=r.runtime_s))
    print(n, rows[-1]["label"], rows[-1]["score"], f"{r.runtime_s:.0f}s", flush=True)
y = np.array([r["label"] for r in rows]); s = np.array([r["score"] for r in rows])
out = dict(n=len(rows), auc=float(roc_auc_score(y, s)), auc_ci=bootstrap_ci(y, s), mean_obs_fake=float(s[y == 1].mean()), mean_obs_real=float(s[y == 0].mean()),
           mean_runtime_s=float(np.mean([r["runtime_s"] for r in rows])), rows=rows)
Path("runs/vlm_eval.json").write_text(json.dumps(out, indent=1)); print({k: v for k, v in out.items() if k != "rows"})
