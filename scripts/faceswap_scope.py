"""Scope boundary (README §1, §6.13): what does the deployed detector of FULLY generated video say about face manipulation?

  df     DeeperForensics-1.0: 11 variants x 1,000 face swaps onto FF++ YouTube videos (clean, re-enacted, 9 perturbed copies).
         Fakes only; the official actor-disjoint test split is also reported on its own.
  ffpp   FaceForensics++ c23: the 1,000 real YouTube originals and 6 x 1,000 manipulations of them (Deepfakes, Face2Face,
         FaceSwap, FaceShifter, NeuralTextures; DeepFakeDetection uses its own actor recordings, whose originals are not here,
         so its AUC against the YouTube originals mixes manipulation with domain).
Neither dataset was seen in training, so every clip is held out. Resumable: clips already in the CSV are skipped.

  python scripts/faceswap_scope.py df|ffpp [N_PER_VARIANT]   -> runs/{deeperforensics,ffpp}_scores.csv, ..._check.json
  (DF_ROOT / FFPP_ROOT override the dataset roots; DEEPFAKE_MODEL=path scores a model other than models/system2.joblib)
"""
import json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

DATASETS = {
    "df": (Path(os.environ.get("DF_ROOT", "/run/media/nigesh/New Volume/DeeperForensics-1.0")), "manipulated_videos", "deeperforensics"),
    "ffpp": (Path(os.environ.get("FFPP_ROOT", "data/raw/FaceForensics++_C23")), ".", "ffpp"),
}
REAL = "original"   # the only real variant (FF++)


def summarize(df: pd.DataFrame, test_ids: set) -> dict:
    out, real = {}, df[df["variant"] == REAL].p
    for v, g in df.groupby("variant"):
        t = g[g["clip"].isin(test_ids)]
        out[v] = {"label": "real" if v == REAL else "fake", "n": len(g), "flagged_fake": float((g.p >= 0.5).mean()),
                  "median_p": float(g.p.median()),
                  "tool_mean": {c[5:]: float(g[c].mean()) for c in g.columns if c.startswith("tool_")}}
        if test_ids: out[v].update(n_test=len(t), flagged_fake_test=float((t.p >= 0.5).mean()) if len(t) else None)
        if v != REAL and len(real): out[v]["auc_vs_original"] = float(roc_auc_score(np.r_[np.zeros(len(real)), np.ones(len(g))], np.r_[real, g.p]))
    return out


if __name__ == "__main__":
    ds = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else None
    root, sub, stem = DATASETS[ds]; vroot = root / sub
    out_csv, out_json = Path(f"runs/{stem}_scores.csv"), Path(f"runs/{stem}_check.json")
    variants = sorted(d.name for d in vroot.iterdir() if d.is_dir() and any(d.glob("*.mp4")))
    split = root / "lists/splits/test.txt"                                       # DF only: official actor-disjoint test split
    test_ids = set(split.read_text().split()) if split.exists() else set()
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(columns=["variant", "clip"])
    seen = set(zip(done["variant"], done["clip"]))
    from deepfake.agent.graph import Agent
    from deepfake.tools.suite2 import Suite2
    ag = Agent(Suite2(), "run_all", use_cm=False, all_windows=True)
    for v in variants:
        for c in sorted(f.name for f in (vroot / v).glob("*.mp4"))[:n]:
            if (v, c) in seen: continue
            try: r = ag.analyze(str(vroot / v / c))
            except Exception as e: print("FAIL", v, c, e, flush=True); continue
            row = {"variant": v, "clip": c, "p": r["p"], **{f"tool_{k}": float(np.mean(s)) for k, s in r["scores"].items()}}
            cols = list(pd.read_csv(out_csv, nrows=0).columns) if out_csv.exists() else list(row)
            if sorted(row) != sorted(cols): print("FAIL", v, c, "tool set differs:", sorted(row)); continue   # appending would shift columns
            pd.DataFrame([row])[cols].to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
        print(v, "done", flush=True)
    res = summarize(pd.read_csv(out_csv), test_ids)
    for v, s in res.items():
        print(f"{v:30s} {s['label']:4s} n={s['n']:4d}  flagged fake {s['flagged_fake']*100:5.1f}%  median p {s['median_p']:.3f}"
              + (f"  AUC vs original {s['auc_vs_original']:.3f}" if "auc_vs_original" in s else ""), flush=True)
    out_json.write_text(json.dumps({"dataset": ds, "variants": res, "threshold": 0.5,
                                    "note": "face manipulation is out of scope; flagged_fake is the false-alarm rate for 'original' and recall otherwise"}, indent=1))
