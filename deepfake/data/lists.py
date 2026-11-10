"""Parsers for the DeeperForensics-1.0 metadata lists (the `lists/` folder).

Fake video names look like ``000_M101.mp4``: FaceForensics++ target video ``000`` with the
face of source actor ``M101`` swapped in. The official train/val/test splits list these
names once and apply to every variant (end_to_end, distortion levels, reenact_postprocess).
"""

from pathlib import Path

SPLITS = ("train", "val", "test")

# Distortion codes used in manipulated_videos_distortions_meta/*.txt
DISTORTIONS = {
    "CS": "color_saturation",
    "CC": "color_contrast",
    "BW": "block_wise",
    "GNC": "gaussian_noise_color",
    "GB": "gaussian_blur",
    "JPEG": "jpeg_compression",
    "VC": "video_compression",
}


def _read_lines(path: Path) -> list[str]:
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def parse_fake_name(name: str) -> tuple[str, str]:
    """``000_M101.mp4`` -> (target_id ``000``, actor ``M101``)."""
    target_id, actor = Path(name).stem.split("_")
    return target_id, actor


def read_splits(lists_dir: Path) -> dict[str, str]:
    """Map fake video file name -> split."""
    out = {}
    for split in SPLITS:
        for name in _read_lines(lists_dir / "splits" / f"{split}.txt"):
            if name in out:
                raise ValueError(f"{name} is in both {out[name]} and {split}")
            out[name] = split
    return out


def read_manipulated(lists_dir: Path) -> list[dict]:
    """All manipulated videos with their variant and distortion metadata."""
    distortions = {}
    for meta in sorted((lists_dir / "manipulated_videos_distortions_meta").glob("*_meta.txt")):
        for line in _read_lines(meta):
            rel_path, *codes = line.split()
            distortions[rel_path] = [(c.split(":")[0], int(c.split(":")[1])) for c in codes]

    records = []
    for rel_path in _read_lines(lists_dir / "manipulated_videos_lists" / "manipulated_videos_list.txt"):
        _, variant, name = rel_path.split("/")
        target_id, actor = parse_fake_name(name)
        dist = distortions.get(rel_path, [])
        records.append({
            "rel_path": rel_path,
            "variant": variant,
            "name": name,
            "target_id": target_id,
            "actor": actor,
            "distortions": ";".join(f"{c}:{lvl}" for c, lvl in dist),
            "n_distortions": len(dist),
            "max_distortion_level": max((lvl for _, lvl in dist), default=0),
        })
    return records


def parse_source_path(rel_path: str) -> dict:
    """Source (real) video path -> actor / lighting / expression / camera.

    Two layouts exist:
      source_videos/M004/light_left/neutral/camera_left/<file>.mp4
      source_videos/M004/BlendShape/camera_down/<file>.mp4   (also BlendShape_extra/<light>/...)
    """
    parts = rel_path.split("/")
    actor = parts[1]
    if parts[2].startswith("BlendShape"):
        light = parts[3] if len(parts) == 6 else None
        expression = parts[2]
    else:
        light, expression = parts[2], parts[3]
    return {"actor": actor, "light": light, "expression": expression, "camera": parts[-2]}


def read_source(lists_dir: Path) -> list[dict]:
    """Real source-actor videos (the missing list is already excluded upstream)."""
    missing = _read_lines(lists_dir / "source_videos_lists" / "source_videos_missing_list.txt")
    records = []
    for rel_path in _read_lines(lists_dir / "source_videos_lists" / "source_videos_list.txt"):
        if any(rel_path.startswith(m + "/") for m in missing):
            continue
        records.append({"rel_path": rel_path, "name": Path(rel_path).name, **parse_source_path(rel_path)})
    return records
