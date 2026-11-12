"""Robustness of the improved system: perturb -> normal pipeline -> agent(run-all, two windows) -> fused probability.

  python scripts/robustness2.py                       # original setting: 50 fake + 50 real, original 8 perturbations
  python scripts/robustness2.py 40 160 runs/x.json    # 40 per held-out generator (160 fakes) + 160 reals, plus unseen codecs
UNSEEN marks perturbation types that no augmentation family covers."""
import json, subprocess, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd

from deepfake.agent.graph import Agent
from deepfake.eval.metrics import summary
from deepfake.tools.suite2 import Suite2
from scripts.robustness import PERT, perturb

EXTRA = {"vp9": ["-c:v", "libvpx-vp9", "-crf", "45", "-b:v", "0", "-deadline", "realtime", "-cpu-used", "8"],
         "av1": ["-c:v", "libsvtav1", "-crf", "50", "-preset", "10"],
         "hevc_crf32": ["-c:v", "libx265", "-crf", "32", "-preset", "ultrafast", "-x265-params", "log-level=none"],
         "colour_gamma": ["-vf", "eq=gamma=1.25:saturation=1.3:contrast=1.1", "-c:v", "libx264", "-crf", "18"]}
UNSEEN = {"blur", "vp9", "av1", "hevc_crf32", "colour_gamma"}

if __name__ == "__main__":
    df = pd.read_csv("data/manifest/synthetic.csv"); rng = np.random.default_rng(7); HELD = ["Sora2", "Veo3", "Latte", "Wan2"]
    big = len(sys.argv) > 1; per_gen, n_real = (int(sys.argv[1]), int(sys.argv[2])) if big else (25, 100)
    out_path = Path(sys.argv[3] if len(sys.argv) > 3 else "runs/robustness2.json")
    idx = np.concatenate([rng.choice(np.where(df.generator.values == g)[0], per_gen, replace=False) for g in HELD] +
                         [rng.choice(np.where((df.label.values == 0) & (df.split.values == "test"))[0], n_real, replace=False)])
    sel = idx if big else idx[::2]; y = df.label.values[sel]
    perts = {**PERT, **EXTRA} if big else PERT
    # MODELS="name=path,name=path" scores several models on the same perturbed clips (features extracted once per clip);
    # with several models the JSON is {model: {perturbation: summary}}, with one it keeps the original flat layout.
    import os
    from deepfake.tools.suite2 import window_features
    spec = [x.split("=") for x in os.environ.get("MODELS", "deployed=" + os.environ.get("MODEL", "models/system2.joblib")).split(",")]
    agents = {k: Agent(Suite2(v), "run_all", use_cm=False, all_windows=True) for k, v in spec}
    out = {k: {} for k in agents}
    # RESUME=1 keeps the perturbations already saved in out_path (same seed, so the same clips) and runs only the rest
    if os.environ.get("RESUME") and out_path.exists():
        prev = json.loads(out_path.read_text()); prev = prev if len(agents) > 1 else {next(iter(agents)): prev}
        out = {k: dict(prev.get(k, {})) for k in agents}
    for name, args in perts.items():
        if all(name in out[k] for k in agents): print(f"skip {name} (saved)", flush=True); continue
        P = {k: [] for k in agents}
        with tempfile.TemporaryDirectory() as td:
            for i in sel:
                src = df.path.iloc[i]
                if args is not None: dst = Path(td) / "v.mp4"; perturb(src, args, dst); src = str(dst)
                cache = {}; prov = lambda k, src=src, cache=cache: cache[k] if k in cache else cache.setdefault(k, window_features(src, 2.0 * k))
                for k, ag in agents.items():
                    try: P[k].append(ag.analyze(src, provider=prov)["p"])
                    except Exception: P[k].append(0.5)
        for k in agents:
            s = summary(y, np.array(P[k])); s["unseen"] = name in UNSEEN; s["n_fake"], s["n_real"] = int(y.sum()), int((1 - y).sum()); out[k][name] = s
            print(f"{k:10s} {name:12s}{'*' if name in UNSEEN else ' '} AUC {s['auc']:.3f}  bal.acc {s['bal_acc']:.3f}  TPR {s['tpr']:.3f}  TNR {s['tnr']:.3f}", flush=True)
        out_path.write_text(json.dumps(out if len(agents) > 1 else out[next(iter(agents))], indent=1))
