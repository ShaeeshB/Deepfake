"""Robustness: re-encode / resize / crop / blur / noise the eval-subset videos, then run the normal pipeline + tools-only fusion."""
import json, subprocess, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd

from deepfake.eval.metrics import summary
from deepfake.tools.suite import ALL_TOOLS, Suite, window_features

PERT = {"clean": None,
        "h264_crf35": ["-c:v", "libx264", "-crf", "35"],
        "h264_crf28": ["-c:v", "libx264", "-crf", "28"],
        "resize_0.5x": ["-vf", "scale=trunc(iw/4)*2:trunc(ih/4)*2", "-c:v", "libx264", "-crf", "18"],
        "crop_80%": ["-vf", "crop=trunc(iw*0.4)*2:trunc(ih*0.4)*2", "-c:v", "libx264", "-crf", "18"],
        "blur": ["-vf", "gblur=sigma=1.5", "-c:v", "libx264", "-crf", "18"],
        "noise": ["-vf", "noise=alls=12:allf=t", "-c:v", "libx264", "-crf", "18"],
        "double_comp": ["-c:v", "libx264", "-crf", "30", "-vf", "scale=trunc(iw*0.375)*2:trunc(ih*0.375)*2"]}


def perturb(src, args, dst):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-an", *args, str(dst)], check=True)


if __name__ == "__main__":
    df = pd.read_csv("data/manifest/synthetic.csv"); idx = np.load("runs/ablation_idx.npy")
    sel = idx[::2]                                     # every other video of the ablation subset (balanced by construction)
    y = df.label.values[sel]; suite = Suite(); out = {}
    for name, args in PERT.items():
        P = []
        with tempfile.TemporaryDirectory() as td:
            for i in sel:
                src = df.path.iloc[i]
                if args is not None: dst = Path(td) / "v.mp4"; perturb(src, args, dst); src = str(dst)
                f = window_features(src, 0.0)
                if f is None: P.append(0.5); continue
                P.append(suite.fuse({t: [suite.score(t, f)] for t in ALL_TOOLS}))
        s = summary(y, np.array(P)); out[name] = s
        print(f"{name:12s} AUC {s['auc']:.3f}  bal.acc {s['bal_acc']:.3f}  TPR {s['tpr']:.3f}  TNR {s['tnr']:.3f}", flush=True)
        Path("runs/robustness.json").write_text(json.dumps(out, indent=1))
