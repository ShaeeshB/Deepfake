"""Per-video preprocessing: probe -> sample frames -> detect/track face -> save crops + metadata.

Output layout under ``processed_dir``:
    faces/<video_id>/f00012.png   face crops, one per sampled frame with a face
    meta/<video_id>.json          probe info, per-frame boxes/landmarks, status
    audio/<video_id>.wav          16 kHz mono audio (only if the video has an audio track)
    index/faces.csv               one row per crop, joined with manifest labels/splits
    index/videos.csv              one row per processed video
"""

import json
import subprocess
import time
import traceback
from pathlib import Path

import pandas as pd

from deepfake.ingest.faces import crop_face, track_primary_face
from deepfake.ingest.video import extract_audio, probe, read_frames, uniform_indices

DONE_STATUSES = ("ok", "no_face")


def meta_path(processed_dir: Path, video_id: str) -> Path:
    return processed_dir / "meta" / f"{video_id}.json"


def is_done(processed_dir: Path, video_id: str) -> bool:
    p = meta_path(processed_dir, video_id)
    if not p.is_file():
        return False
    return json.loads(p.read_text()).get("status") in DONE_STATUSES


def process_video(row: dict, cfg: dict, detector, processed_dir: Path) -> dict:
    pcfg = cfg["preprocess"]
    video_id = row["video_id"]
    meta = {"video_id": video_id, "path": row["abs_path"], "label": int(row["label"]),
            "split": row["split"], "variant": row["variant"]}
    t0 = time.time()
    try:
        info = probe(row["abs_path"])
        meta["probe"] = info

        indices = uniform_indices(info["n_frames"], pcfg["frames_per_video"])
        indices, frames = read_frames(row["abs_path"], indices, info["width"], info["height"])
        dets = [detector.detect(f) for f in frames]
        chosen = track_primary_face(dets, min_size=pcfg["min_face_size"])

        face_dir = processed_dir / "faces" / video_id
        face_dir.mkdir(parents=True, exist_ok=True)
        ccfg = pcfg["crop"]
        ext = "jpg" if ccfg["format"] == "jpg" else "png"
        records = []
        for idx, frame, frame_dets, det in zip(indices, frames, dets, chosen):
            rec = {"frame": idx, "n_faces": len(frame_dets)}
            if det is not None:
                img, (x0, y0, side) = crop_face(frame, det, ccfg["margin"], ccfg["size"])
                fname = f"f{idx:05d}.{ext}"
                if ext == "jpg":
                    img.save(face_dir / fname, quality=ccfg["jpeg_quality"])
                else:
                    img.save(face_dir / fname, compress_level=1)
                rec.update({
                    "crop": fname,
                    "bbox": [round(float(v), 1) for v in det[:4]],
                    "landmarks": [round(float(v), 1) for v in det[4:14]],
                    "score": round(float(det[14]), 4),
                    "crop_box": [x0, y0, side],
                })
            records.append(rec)
        meta["frames"] = records
        meta["n_sampled"] = len(records)
        meta["n_faces"] = sum("crop" in r for r in records)

        acfg = pcfg["audio"]
        if acfg["extract"] and info["has_audio"]:
            audio_file = processed_dir / "audio" / f"{video_id}.wav"
            extract_audio(row["abs_path"], audio_file, acfg["sample_rate"])
            meta["audio"] = str(audio_file.relative_to(processed_dir))

        meta["status"] = "ok" if meta["n_faces"] else "no_face"
    except subprocess.CalledProcessError as e:
        meta["status"] = "error"
        stderr = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        meta["error"] = (stderr.strip() or str(e))[-2000:]
    except Exception:
        meta["status"] = "error"
        meta["error"] = traceback.format_exc()[-2000:]
    meta["seconds"] = round(time.time() - t0, 2)

    out = meta_path(processed_dir, video_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=1))
    return meta


def build_index(processed_dir: Path, manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collect all meta JSONs into video- and crop-level CSVs joined with the manifest."""
    videos, faces = [], []
    for p in sorted((processed_dir / "meta").rglob("*.json")):
        m = json.loads(p.read_text())
        probe_info = m.get("probe", {})
        videos.append({
            "video_id": m["video_id"], "status": m["status"],
            "n_sampled": m.get("n_sampled", 0), "n_faces": m.get("n_faces", 0),
            "width": probe_info.get("width"), "height": probe_info.get("height"),
            "fps": probe_info.get("fps"), "n_frames": probe_info.get("n_frames"),
            "has_audio": probe_info.get("has_audio"), "audio": m.get("audio"),
            "seconds": m.get("seconds"),
            "error": m["error"].strip().splitlines()[-1] if m.get("error") else None,
        })
        for r in m.get("frames", []):
            if "crop" in r:
                faces.append({
                    "video_id": m["video_id"], "frame": r["frame"],
                    "crop_path": f"faces/{m['video_id']}/{r['crop']}",
                    "det_score": r["score"], "face_w": r["bbox"][2], "face_h": r["bbox"][3],
                })

    keep = ["video_id", "label", "split", "variant", "dataset", "target_id", "actor",
            "distortions", "max_distortion_level"]
    videos_df = pd.DataFrame(videos)
    faces_df = pd.DataFrame(faces, columns=["video_id", "frame", "crop_path", "det_score", "face_w", "face_h"])
    if len(videos_df):
        for col in ("n_sampled", "n_faces", "width", "height", "n_frames"):
            videos_df[col] = videos_df[col].astype("Int64")
        videos_df = videos_df.merge(manifest[keep], on="video_id", how="left")
    faces_df = faces_df.merge(manifest[keep], on="video_id", how="left")

    index_dir = processed_dir / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    videos_df.to_csv(index_dir / "videos.csv", index=False)
    faces_df.to_csv(index_dir / "faces.csv", index=False)
    return videos_df, faces_df
