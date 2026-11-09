"""System ablations on the held-out system split subset (fixed-seed sample). Tools are trained without Sora2/Veo3/Latte/Wan2.

configs: best_single | tools_only | +vlm_evidence | +rag | scripted_agent | full_agent
Reports AUC, balanced accuracy, tool calls, cost units and wall time per video, with bootstrap CIs.
"""
import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd

from deepfake.agent.graph import Agent
from deepfake.eval.metrics import bootstrap_ci, summary
from deepfake.rag.kb import Retriever
from deepfake.tools.suite import Suite

N_PER_GEN, N_REAL = int(sys.argv[1]) if len(sys.argv) > 1 else 25, int(sys.argv[2]) if len(sys.argv) > 2 else 100
CONFIGS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["best_single", "tools_only", "+rag", "scripted_agent", "full_agent"]
HELD = ["Sora2", "Veo3", "Latte", "Wan2"]
TAG = sys.argv[4] if len(sys.argv) > 4 else ""
df = pd.read_csv("data/manifest/synthetic.csv")
ch = [np.load(f, allow_pickle=True) for f in sorted(Path("data/features/ViT-L-14").glob("chunk_*.npz"))]
cat = lambda k: np.concatenate([c[k] for c in ch])
E = cat("emb").astype(np.float32); E /= np.linalg.norm(E, axis=-1, keepdims=True) + 1e-8
T, F, NF = cat("temporal"), cat("freq"), cat("n_frames")
rng = np.random.default_rng(7)
pick = lambda ix, n: ix if n <= 0 else rng.choice(ix, n, replace=False)      # n <= 0 -> all
idx = np.concatenate([pick(np.where(df.generator.values == g)[0], N_PER_GEN) for g in HELD] +
                     [pick(np.where((df.label.values == 0) & (df.split.values == "test"))[0], N_REAL)])
y = df.label.values[idx]
cached = lambda i: dict(emb=E[i], temporal=T[i], freq=F[i], n_frames=NF[i], start=0.0)
suite, ret = Suite(), Retriever()
res_all = {}
for cfg in CONFIGS:
    t0 = time.time(); p, calls, cost, esc, traces = [], [], [], [], []
    if cfg == "best_single":
        p = [suite.score("synth_video", cached(i)) for i in idx]; calls = cost = [1] * len(idx); esc = [0] * len(idx)
    else:
        ag = {"tools_only": Agent(suite, "run_all", use_cm=False), "+rag": Agent(suite, "run_all", use_cm=True, retriever=ret),
              "scripted_agent": Agent(suite, "scripted", use_cm=True, retriever=ret), "full_agent": Agent(suite, "llm", use_cm=True, retriever=ret)}[cfg]
        for n, i in enumerate(idx):
            r = ag.analyze(df.path.iloc[i], cached=cached(i)); p.append(r["p"]); calls.append(r["calls"]); cost.append(r["cost"])
            esc.append(int(len(r["taken"]) > 0)); traces.append(r["trace"])
            if n % 20 == 0: print(f"  {cfg} {n}/{len(idx)}  {time.time()-t0:.0f}s", flush=True)
    p = np.array(p); s = summary(y, p); s["auc_ci"] = bootstrap_ci(y, p)
    s.update(mean_calls=float(np.mean(calls)), mean_cost=float(np.mean(cost)), escalation_rate=float(np.mean(esc)), wall_s_per_video=(time.time() - t0) / len(idx))
    res_all[cfg] = s; np.save(f"runs/ablation{TAG}_{cfg}_p.npy", p)
    print(f"{cfg:16s} AUC {s['auc']:.3f} {s['auc_ci']}  bal.acc {s['bal_acc']:.3f}  TPR {s['tpr']:.3f} TNR {s['tnr']:.3f}  calls {s['mean_calls']:.1f}  esc {s['escalation_rate']:.2f}  {s['wall_s_per_video']:.1f}s/video", flush=True)
    Path(f"runs/ablation{TAG}.json").write_text(json.dumps(res_all, indent=1))
np.save(f"runs/ablation{TAG}_idx.npy", idx)
