"""Build the video-level manifest: one row per video with label, split and metadata."""

import random
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from deepfake.data.lists import parse_fake_name, read_manipulated, read_source, read_splits

COLUMNS = [
    "video_id", "label", "dataset", "variant", "split", "rel_path", "abs_path", "exists",
    "target_id", "actor", "light", "expression", "camera",
    "distortions", "n_distortions", "max_distortion_level",
]


def sample_diverse(records: list[dict], k: int | None, rng: random.Random) -> list[dict]:
    """Pick k records, greedily covering as many light/expression/camera values as possible."""
    if k is None or len(records) <= k:
        return list(records)
    pool = records[:]
    rng.shuffle(pool)
    seen = Counter()
    chosen = []
    for _ in range(k):
        best = min(range(len(pool)), key=lambda i: sum(
            seen[(f, pool[i][f])] for f in ("light", "expression", "camera")))
        rec = pool.pop(best)
        for f in ("light", "expression", "camera"):
            seen[(f, rec[f])] += 1
        chosen.append(rec)
    return chosen


def build_manifest(cfg: dict) -> pd.DataFrame:
    paths, mcfg = cfg["paths"], cfg["manifest"]
    lists_dir = paths["lists_dir"]
    df_root: Path = paths["deeperforensics_root"]
    rng = random.Random(mcfg["seed"])

    name_split = read_splits(lists_dir)
    target_split = {parse_fake_name(n)[0]: s for n, s in name_split.items()}
    actor_split = {parse_fake_name(n)[1]: s for n, s in name_split.items()}

    rows = []
    variants = set(mcfg["fake_variants"])
    for rec in read_manipulated(lists_dir):
        if rec["variant"] not in variants:
            continue
        rows.append({
            **rec,
            "video_id": f"df/{rec['variant']}/{Path(rec['name']).stem}",
            "label": 1,
            "dataset": "deeperforensics",
            "split": name_split[rec["name"]],
            "abs_path": df_root / rec["rel_path"],
        })

    real = mcfg["real_sources"]
    if real.get("ffpp_originals"):
        for target_id, split in sorted(target_split.items()):
            rows.append({
                "video_id": f"ffpp/original/{target_id}",
                "label": 0,
                "dataset": "faceforensics++",
                "variant": "ffpp_original",
                "split": split,
                "target_id": target_id,
                "rel_path": f"{target_id}.mp4",
                "abs_path": paths["ffpp_originals_dir"] / f"{target_id}.mp4",
            })

    src_cfg = real.get("source_videos") or {}
    if src_cfg.get("enabled"):
        by_actor = defaultdict(list)
        for rec in read_source(lists_dir):
            by_actor[rec["actor"]].append(rec)
        for actor in sorted(by_actor):
            if actor not in actor_split:
                continue  # actor never used in a fake, so it has no official split
            recs = by_actor[actor]
            regular = [r for r in recs if not r["expression"].startswith("BlendShape")]
            # A few actors (e.g. M104, W010) only have BlendShape recordings; keep those
            # rather than dropping the actor from the real class.
            if regular and not src_cfg.get("include_blendshape"):
                recs = regular
            for rec in sample_diverse(recs, src_cfg.get("max_per_actor"), rng):
                rows.append({
                    **rec,
                    "video_id": f"df/source/{Path(rec['name']).stem}",
                    "label": 0,
                    "dataset": "deeperforensics",
                    "variant": "source",
                    "split": actor_split[actor],
                    "abs_path": df_root / rec["rel_path"],
                })

    df = pd.DataFrame(rows).reindex(columns=COLUMNS)
    if df["video_id"].duplicated().any():
        raise ValueError(f"duplicate video ids: {df.loc[df['video_id'].duplicated(), 'video_id'].tolist()[:5]}")
    df["exists"] = df["abs_path"].map(lambda p: Path(p).is_file())
    df["abs_path"] = df["abs_path"].astype(str)
    for col in ("n_distortions", "max_distortion_level"):
        df[col] = df[col].fillna(0).astype(int)
    return df


def summarize(df: pd.DataFrame) -> str:
    table = df.pivot_table(index="variant", columns="split", values="video_id",
                           aggfunc="count", fill_value=0)[["train", "val", "test"]]
    table["on_disk"] = df.groupby("variant")["exists"].sum()
    labels = df.groupby(["split", "label"]).size().unstack(fill_value=0).rename(columns={0: "real", 1: "fake"})
    return f"{table}\n\n{labels.loc[['train', 'val', 'test']]}"
