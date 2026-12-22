"""Source list for the FaceForensics++ c23 originals as a real source (README §6.7) -> data/manifest/ffpp_rows.csv for
scripts/append_sources.py. Split by the official FF++ split, not the usual MD5 half, so that the system and the face-manipulation
probe (scripts/faceswap_train.py) train on the same clips: official train -> train (720), official val + test -> test2 (280).

  python scripts/prep_ffpp_real.py
"""
import json
from pathlib import Path

import pandas as pd

FFPP = Path("data/raw/FaceForensics++_C23")

if __name__ == "__main__":
    train = {i for pair in json.loads((FFPP / "splits" / "train.json").read_text()) for i in pair}
    paths = sorted((FFPP / "original").glob("*.mp4")); assert len(paths) == 1000, len(paths)
    rows = pd.DataFrame(dict(path=[str(p) for p in paths], source_dataset="ffpp", label=0, generator="real",
                             split=["train" if p.stem in train else "test2" for p in paths]))
    rows.to_csv("data/manifest/ffpp_rows.csv", index=False); print(rows.split.value_counts().to_dict())
