"""VLM inspector as a weak standalone signal (evidence only; never fused). Two prompt designs, both fixed before evaluation:
  anomalies  the inspector's anomaly count (deepfake.vlm.inspector.inspect)        -> auc
  judge      the VLM's own 0-100 likelihood that the clip is AI-generated (judge)  -> judge_auc
  python scripts/eval_vlm.py [N=30] [TAG]      (DEEPFAKE_VLM=qwen3vl-4b|qwen2.5vl-3b)  -> runs/vlm_eval[TAG].json"""
import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

from deepfake.eval.metrics import bootstrap_ci
from deepfake.ingest.normalize import load_frames
from deepfake.agent.llm import vlm_name
from deepfake.vlm.inspector import inspect, judge

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30; TAG = sys.argv[2] if len(sys.argv) > 2 else ""   # e.g. _qwen3vl
df = pd.read_csv("data/manifest/synthetic.csv"); idx = np.load("runs/ablation_idx.npy")
rng = np.random.default_rng(5); y_all = df.label.values[idx]
sel = np.concatenate([rng.choice(idx[y_all == 1], N // 2, replace=False), rng.choice(idx[y_all == 0], N - N // 2, replace=False)])
rows, t0 = [], time.time()
for n, i in enumerate(sel):
    fr, k = load_frames(df.path.iloc[i]); r = inspect(fr, 1); js, why = judge(fr)
    rows.append(dict(i=int(i), label=int(df.label.values[i]), generator=df.generator.values[i], score=r.score, n_obs=len(r.evidence), obs=[e.detail for e in r.evidence],
                     runtime_s=r.runtime_s, judge=js, judge_reason=why))
    print(n, rows[-1]["label"], rows[-1]["score"], f"{r.runtime_s:.0f}s", flush=True)
y = np.array([r["label"] for r in rows]); s = np.array([r["score"] for r in rows])
j = np.array([r["judge"] for r in rows])
out = dict(model=vlm_name(), n=len(rows), auc=float(roc_auc_score(y, s)), auc_ci=bootstrap_ci(y, s), judge_auc=float(roc_auc_score(y, j)), judge_auc_ci=bootstrap_ci(y, j),
           judge_flagged_fake=float((j[y == 1] >= .5).mean()), judge_flagged_real=float((j[y == 0] >= .5).mean()), mean_obs_fake=float(s[y == 1].mean()), mean_obs_real=float(s[y == 0].mean()),
           mean_runtime_s=float(np.mean([r["runtime_s"] for r in rows])), rows=rows)
Path(f"runs/vlm_eval{TAG}.json").write_text(json.dumps(out, indent=1)); print({k: v for k, v in out.items() if k != "rows"})
