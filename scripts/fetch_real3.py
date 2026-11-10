"""Download a third batch of real-video sources, chosen to be unlike GenVideo / Pexels / HMDB51 / SSv2 (README §8, limitation 1).

  epic      lightly-ai/epic-kitchens-100-clips    head-mounted kitchen video          (CC BY-NC 4.0)
  charades  jinyoungkim/Charades                  crowd-sourced home video, 480p      (Allen AI Charades licence, non-commercial)
  mixkit    FastVideo/Mixkit-Src                  stock footage from a second stock provider
  dashcam   qutegocentric/Australian_Roads_Dashcam_Driving   in-car dashcam             (CC BY-NC 4.0)
  davis     emirkisa/DAVIS-2017-480p-mp4          curated high-quality scenes, raw (non-overlay) versions only (CC BY-NC 4.0)

A fixed random sample (seed 3) of files per source is downloaded to data/raw/real3/<source>/ and listed in
data/manifest/real3.csv (source, path). Resumable: files already present are skipped.

  HF_HUB_DISABLE_XET=1 python scripts/fetch_real3.py
"""
import os, sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

SOURCES = {"epic": ("lightly-ai/epic-kitchens-100-clips", 600, lambda f: f.endswith(".mp4")),
           "charades": ("jinyoungkim/Charades", 400, lambda f: f.endswith(".mp4")),
           "mixkit": ("FastVideo/Mixkit-Src", 600, lambda f: f.endswith(".mp4")),
           "dashcam": ("qutegocentric/Australian_Roads_Dashcam_Driving", 10_000, lambda f: f.endswith(".mp4")),
           "davis": ("emirkisa/DAVIS-2017-480p-mp4", 10_000, lambda f: f.endswith(".mp4") and "_raw_" in f)}
ROOT = Path("data/raw/real3"); MAN = Path("data/manifest/real3.csv")

if __name__ == "__main__":
    api, rows = HfApi(), []
    only = sys.argv[1:] or list(SOURCES)
    for src, (repo, n, keep) in SOURCES.items():
        files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset") if keep(f))
        if src == "mixkit":                                   # several clips are cut from one stock video: one clip per video
            seen = {}; [seen.setdefault(f.split("_clip_")[0], f) for f in files]; files = sorted(seen.values())
        pick = sorted(np.random.default_rng(3).choice(files, min(n, len(files)), replace=False)) if len(files) > n else files
        out = ROOT / src; out.mkdir(parents=True, exist_ok=True)
        for k, f in enumerate(pick):
            dst = out / f.replace("/", "__")
            if src in only and not dst.exists():
                for attempt in range(4):
                    try:
                        p = hf_hub_download(repo, f, repo_type="dataset", local_dir=out / ".hf"); Path(p).rename(dst); break
                    except Exception as e:
                        print("retry", src, f, type(e).__name__, flush=True)
            if dst.exists(): rows.append((src, str(dst)))
            if k % 50 == 0: print(src, k, "/", len(pick), flush=True)
        print("done", src, sum(r[0] == src for r in rows), flush=True)
    MAN.parent.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows, columns=["source", "path"]).to_csv(MAN, index=False)
    print(pd.DataFrame(rows, columns=["source", "path"]).groupby("source").size())
