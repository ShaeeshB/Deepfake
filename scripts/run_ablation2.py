"""Ablations for the improved system (CLIP + multi-layer CLIP + hand-crafted tools; two windows) on the held-out system split.
  python scripts/run_ablation2.py <n_per_gen|0=all> <n_real|0=all> <configs> [tag]
configs: best_single tools_only tools_only_2win +rag scripted_agent full_agent
"""
import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from deepfake.agent.graph import Agent
from deepfake.eval.metrics import bootstrap_ci, summary
from deepfake.rag.kb import Retriever
from deepfake.tools.suite2 import Suite2
from deepfake.tools.system2 import Data

N_PER_GEN, N_REAL = int(sys.argv[1]), int(sys.argv[2]); CONFIGS = sys.argv[3].split(","); TAG = sys.argv[4] if len(sys.argv) > 4 else ""
HELD = ["Sora2", "Veo3", "Latte", "Wan2"]
d = Data(); df = d.df; rng = np.random.default_rng(7)
pick = lambda ix, n: ix if n <= 0 else rng.choice(ix, n, replace=False)
idx = np.concatenate([pick(np.where(df.generator.values == g)[0], N_PER_GEN) for g in HELD] + [pick(np.where((d.y == 0) & (d.sp == "test"))[0], N_REAL)])
y = d.y[idx]


def feats(i, k):
    if k == 0:
        return dict(emb=dict(clip=d.bank["clip"]["w0"][i].astype(np.float32), ml=d.bank["ml"]["w0"][i].astype(np.float32)),
                    temporal=d.hand["temporal"][i], freq=d.hand["freq"][i], n_frames=16, start=0.0)
    w = ("w0", "w2")[k] if k < 2 else None
    return dict(emb=dict(clip=d.bank["clip"][w][i].astype(np.float32)), n_frames=16, start=2.0 * k) if w and d.valid[w][i] else None


suite = Suite2(); ret = Retriever(); res_all = {}
for cfg in CONFIGS:
    t0 = time.time(); p, calls, cost, esc = [], [], [], []
    if cfg == "best_single":
        p = [suite.score("synth_video", feats(i, 0)) for i in idx]; calls = cost = [1] * len(idx); esc = [0] * len(idx)
    else:
        ag = {"tools_only": Agent(suite, "run_all", use_cm=False), "tools_only_2win": Agent(suite, "run_all", use_cm=False, all_windows=True),
              "+rag": Agent(suite, "run_all", use_cm=True, retriever=ret, all_windows=True),
              "scripted_agent": Agent(suite, "scripted", use_cm=True, retriever=ret), "full_agent": Agent(suite, "llm", use_cm=True, retriever=ret)}[cfg]
        for n, i in enumerate(idx):
            r = ag.analyze(df.path.iloc[i], cached=feats(i, 0), provider=lambda k, i=i: feats(i, k))
            p.append(r["p"]); calls.append(r["calls"]); cost.append(r["cost"]); esc.append(int(len(r["taken"]) > 0))
            if n % 100 == 0: print(f"  {cfg} {n}/{len(idx)}  {time.time()-t0:.0f}s", flush=True)
    p = np.array(p); s = summary(y, p); s["auc_ci"] = bootstrap_ci(y, p)
    s.update(mean_calls=float(np.mean(calls)), mean_cost=float(np.mean(cost)), escalation_rate=float(np.mean(esc)), wall_s_per_video=(time.time() - t0) / len(idx))
    res_all[cfg] = s; np.save(f"runs/ablation2{TAG}_{cfg}_p.npy", p)
    print(f"{cfg:16s} AUC {s['auc']:.3f} [{s['auc_ci'][0]:.3f},{s['auc_ci'][1]:.3f}]  bal.acc {s['bal_acc']:.3f}  TPR {s['tpr']:.3f} TNR {s['tnr']:.3f}  calls {s['mean_calls']:.1f}  esc {s['escalation_rate']:.2f}  {s['wall_s_per_video']:.2f}s/video", flush=True)
    Path(f"runs/ablation2{TAG}.json").write_text(json.dumps(res_all, indent=1))
np.save(f"runs/ablation2{TAG}_idx.npy", idx)
