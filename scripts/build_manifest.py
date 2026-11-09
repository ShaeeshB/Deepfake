"""Build data/manifest/videos.csv from the DeeperForensics lists and report what is on disk.

    python scripts/build_manifest.py [--config configs/data.yaml]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepfake.config import load_config  # noqa: E402
from deepfake.data.manifest import build_manifest, summarize  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    df = build_manifest(cfg)
    out = cfg["paths"]["manifest"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(summarize(df))
    print(f"\n{len(df)} videos ({df['exists'].sum()} found on disk) -> {out}")
    missing = df.loc[~df["exists"]].groupby("dataset").size()
    if len(missing):
        roots = {"deeperforensics": cfg["paths"]["deeperforensics_root"],
                 "faceforensics++": cfg["paths"]["ffpp_originals_dir"]}
        print("Not on disk yet (set paths in the config once downloaded):")
        for dataset, n in missing.items():
            print(f"  {dataset}: {n} videos, expected under {roots[dataset]}")


if __name__ == "__main__":
    main()
