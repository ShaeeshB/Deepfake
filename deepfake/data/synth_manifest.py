"""Manifest for the fully-synthetic video track.

Columns: video_id, path, origin (real|synthetic), label (0|1), generator, source_dataset, split.

Splits (seed-fixed, deterministic):
  - GenVideo reals: 70/10/20 train/val/test, random.
  - GenVideo fakes: generators in UNSEEN_GENVIDEO are held out entirely ("unseen_test");
    the rest are split 70/10/20 per generator.
  - Modern generators (Sora 2, Veo 3, Kling, Wan 2, HunyuanVideo) are all "unseen_test".
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw/ex")
MODERN = {"sora2": "Sora2", "veo3": "Veo3", "kling": "Kling", "wan2": "Wan2", "hunyuan": "HunyuanVideo"}
UNSEEN_GENVIDEO = {"Pika", "Latte"}


def build(seed: int = 1337) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for js in sorted(RAW.glob("gv*/*.json")):
        m = json.loads(js.read_text())
        gen = "real" if m["label"] == "real" else m["generator"].replace("COG", "cog").replace("ST2V", "st2v")
        rows.append(dict(video_id=f"gv/{js.parent.name}/{js.stem}", path=str(js.with_suffix(".mp4")),
                         origin="real" if gen == "real" else "synthetic", label=int(gen != "real"),
                         generator=gen, source_dataset="genvideo"))
    for d, gen in MODERN.items():
        for p in sorted((RAW / d).glob("*.mp4")):
            rows.append(dict(video_id=f"{d}/{p.stem}", path=str(p), origin="synthetic", label=1,
                             generator=gen, source_dataset=d))
    df = pd.DataFrame(rows)
    split = np.empty(len(df), dtype=object)
    for _, idx in df.groupby("generator").indices.items():
        gen = df.generator.iloc[idx[0]]
        if gen in MODERN.values() or gen in UNSEEN_GENVIDEO:
            split[idx] = "unseen_test"; continue
        u = rng.random(len(idx))
        split[idx] = np.where(u < 0.7, "train", np.where(u < 0.8, "val", "test"))
    df["split"] = split
    return df


if __name__ == "__main__":
    df = build()
    Path("data/manifest").mkdir(parents=True, exist_ok=True)
    df.to_csv("data/manifest/synthetic.csv", index=False)
    print(df.groupby(["split", "origin"]).size().unstack(fill_value=0))
    print(df[df.split == "unseen_test"].generator.value_counts())
