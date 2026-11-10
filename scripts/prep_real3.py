"""Source list for the third batch of real clips (scripts/fetch_real3.py) -> data/manifest/real3_rows.csv for scripts/append_sources.py.
Same train / test2 assignment as the second batch (MD5 of the path; scripts/extract_real2.new_source_split). Clips that ffprobe
cannot read are skipped.

  python scripts/prep_real3.py
"""
import subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from scripts.extract_real2 import new_source_split


def readable(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width", "-of", "csv=p=0", p], capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip() != ""


if __name__ == "__main__":
    src = pd.read_csv("data/manifest/real3.csv"); ok = [readable(p) for p in src.path]
    rows = pd.DataFrame(dict(path=src.path[ok], source_dataset=src.source[ok], label=0, generator="real", split=[new_source_split(p) for p in src.path[ok]]))
    rows.to_csv("data/manifest/real3_rows.csv", index=False)
    print(f"{sum(ok)} readable of {len(ok)}"); print(rows.groupby(["source_dataset", "split"]).size())
