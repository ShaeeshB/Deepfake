"""Shortcut baselines under the SAME leave-one-generator-out protocol as the detector.

 meta     : raw container metadata (fps, w, h, duration, bitrate, codec) -- expected to leak (justifies normalisation)
 lowlevel : colour/brightness/sharpness/edge statistics of the NORMALISED frames (no CLIP, no learned artifacts)
If `lowlevel` scores near the detector, the detector is not demonstrably using generation artifacts.
"""
import json, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, lightgbm as lgb, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

from deepfake.ingest.normalize import load_frames


def meta(p):
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,r_frame_rate,codec_name:format=duration,bit_rate", "-of", "json", p], capture_output=True, text=True).stdout
    try:
        j = json.loads(o); s = j["streams"][0]; n, d = s["r_frame_rate"].split("/")
        return [s["width"], s["height"], int(n) / max(int(d), 1), float(j["format"].get("duration", 0) or 0),
                float(j["format"].get("bit_rate", 0) or 0), hash(s["codec_name"]) % 1000]
    except Exception:
        return [0] * 6


def lowlevel(p):
    fr, n = load_frames(p)
    f = fr[::2].astype(np.float32); g = np.stack([cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_RGB2GRAY) for x in f])
    hsv = np.stack([cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_RGB2HSV) for x in f]).astype(np.float32)
    lap = [cv2.Laplacian(x, cv2.CV_32F).var() for x in g]; edge = [(cv2.Canny(x, 100, 200) > 0).mean() for x in g]
    return np.concatenate([f.mean((0, 1, 2)), f.std((0, 1, 2)), hsv.mean((0, 1, 2)), hsv.std((0, 1, 2)),
                           [np.mean(lap), np.std(lap), np.mean(edge), g.std(0).mean()]]).astype(np.float32)


if __name__ == "__main__":
    df = pd.read_csv("data/manifest/synthetic.csv"); cache = Path("data/features/shortcuts.npz")
    old = np.load(cache) if cache.exists() else None; n0 = len(old["meta"]) if old is not None else 0     # resumable: only new rows
    with ProcessPoolExecutor(12) as ex:
        Mn = np.array(list(ex.map(meta, df.path[n0:], chunksize=64))).reshape(-1, 6)
        Ln = np.stack(list(ex.map(lowlevel, df.path[n0:], chunksize=16))) if len(df) > n0 else np.zeros((0, 16), np.float32)
    M = np.concatenate([old["meta"], Mn]) if old is not None else Mn; L = np.concatenate([old["lowlevel"], Ln]) if old is not None else Ln
    np.savez(cache, meta=M, lowlevel=L)
    y = df.label.values; gen = df.generator.values; sp = df.split.values
    # same pools as scripts/system2.py: training reals include the new-source train halves; external (ext_test) clips never train
    real_test = np.where((y == 0) & (sp == "test"))[0]; real_pool = np.where((y == 0) & (sp == "train"))[0]
    real_test2 = np.where((y == 0) & (sp == "test2"))[0]; src = df.source_dataset.values
    fakes = np.where((y == 1) & ~np.isin(sp, ["test", "ext_test"]))[0]; out = {}
    for name, X in (("meta", M), ("lowlevel", L)):
        aucs, bals, fpr2 = [], [], []
        for g in sorted(set(gen[fakes])):
            tr = np.concatenate([fakes[gen[fakes] != g], real_pool]); held = np.concatenate([np.where(gen == g)[0], real_test])
            m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, class_weight="balanced", verbose=-1, random_state=0).fit(X[tr], y[tr])
            p = m.predict_proba(X[held])[:, 1]; yy = y[held]
            aucs.append(roc_auc_score(yy, p)); bals.append(((p[yy == 1] >= .5).mean() + (p[yy == 0] < .5).mean()) / 2)
            fpr2.append(m.predict_proba(X[real_test2])[:, 1] >= .5)
        f2 = np.mean(fpr2, 0)                         # per-clip flag rate over the folds
        out[name] = {"logo_macro_auc": float(np.mean(aucs)), "logo_macro_bal_acc": float(np.mean(bals)), "min_generator_auc": float(np.min(aucs)),
                     "folds": len(aucs), "new_source_fpr": {s: float(f2[src[real_test2] == s].mean()) for s in np.unique(src[real_test2])}}
        print(f"{name:9s} LOGO macro AUC {np.mean(aucs):.3f}  bal.acc {np.mean(bals):.3f}  (min gen AUC {np.min(aucs):.3f})  new-source FPR "
              + " ".join(f"{k} {v*100:.0f}%" for k, v in out[name]["new_source_fpr"].items()), flush=True)
    Path("runs/shortcut_checks.json").write_text(json.dumps(out, indent=1))
