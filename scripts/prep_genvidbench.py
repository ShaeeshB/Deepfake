"""Unpack the downloaded GenVidBench subset and write the source list for scripts/append_sources.py.

GenVidBench (Ni et al., AAAI 2026) is a separate benchmark from GenVideo, so its clips test cross-dataset generalisation.
Only the fake archives that fit this connection were downloaded (its real videos come in 49 GB and 80 GB archives):
  OpenAI_Sora.zip  -> generator "GVB-Sora"    (51 OpenAI demo clips)          split ext_test (never trained on)
  keling.zip       -> generator "GVB-Kling"   (Kling text/image-to-video)      split ext_test, at most 500
  mora.rar         -> generator "GVB-Mora"    (a generator not in GenVideo)    split ext_test, at most 500
  ms.rar           -> generator "ModelScope"  (short 256 px clips, Latte-like) MD5 of the path: half train, half ext_test, at most 1,000
Real clips for these tests are the existing held-out reals (GenVideo test split and the new-source test2 halves).

  python scripts/prep_genvidbench.py   -> data/raw/genvidbench/<name>/..., data/manifest/genvidbench_rows.csv
"""
import hashlib, subprocess, sys
from pathlib import Path

import numpy as np, pandas as pd

ROOT = Path("data/raw/genvidbench"); OUT = Path("data/manifest/genvidbench_rows.csv")
ARCH = {"OpenAI_Sora.zip": ("GVB-Sora", 10_000), "keling.zip": ("GVB-Kling", 500), "mora.rar": ("GVB-Mora", 500), "ms.rar": ("ModelScope", 1000)}
VIDEO = {".mp4", ".avi", ".mov", ".webm", ".mkv", ".gif"}


def split_for(gen, path):
    if gen != "ModelScope": return "ext_test"
    return "train" if int(hashlib.md5(str(path).encode()).hexdigest(), 16) % 2 == 0 else "ext_test"


if __name__ == "__main__":
    rows = []
    for arch, (gen, cap) in ARCH.items():
        a = ROOT / arch; dest = ROOT / gen
        if not a.exists(): print("missing", arch); continue
        if not dest.exists() or not any(dest.rglob("*")):
            dest.mkdir(parents=True, exist_ok=True)
            r = subprocess.run(["7z", "x", "-y", f"-o{dest}", str(a), "-xr!__MACOSX"], capture_output=True, text=True)
            if r.returncode != 0: print("extract failed", arch, r.stderr[-300:]); continue
        vids = sorted(p for p in dest.rglob("*") if p.suffix.lower() in VIDEO and not p.name.startswith("._") and p.stat().st_size > 10_000)
        pick = sorted(np.random.default_rng(4).choice(vids, cap, replace=False)) if len(vids) > cap else vids
        rows += [dict(path=str(p), source_dataset="genvidbench", label=1, generator=gen, split=split_for(gen, p)) for p in pick]
        print(f"{gen}: {len(vids)} videos, using {len(pick)}", flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT, index=False); print(df.groupby(["generator", "split"]).size())
