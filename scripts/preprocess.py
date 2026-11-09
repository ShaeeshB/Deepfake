"""Extract face crops, per-frame metadata and audio for every video in the manifest.

Resumable: videos whose meta JSON already reports ok/no_face are skipped.

    python scripts/preprocess.py                         # everything on disk
    python scripts/preprocess.py --split train --variants end_to_end ffpp_original --limit 20
    python scripts/preprocess.py --index-only            # just rebuild index/*.csv
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from deepfake.config import load_config  # noqa: E402
from deepfake.ingest.faces import build_detector  # noqa: E402
from deepfake.ingest.pipeline import build_index, is_done, process_video  # noqa: E402

_worker = {}


def _init_worker(cfg):
    _worker["cfg"] = cfg
    _worker["detector"] = build_detector(cfg["preprocess"]["detector"])


def _run(row):
    cfg = _worker["cfg"]
    meta = process_video(row, cfg, _worker["detector"], cfg["paths"]["processed_dir"])
    return meta["video_id"], meta["status"], meta.get("error")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--manifest", help="override paths.manifest")
    ap.add_argument("--split", nargs="+", choices=["train", "val", "test"])
    ap.add_argument("--variants", nargs="+", help="e.g. end_to_end ffpp_original source")
    ap.add_argument("--limit", type=int, help="max videos per (variant, split) group")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--overwrite", action="store_true", help="reprocess videos that are already done")
    ap.add_argument("--index-only", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    processed_dir = cfg["paths"]["processed_dir"]
    manifest = pd.read_csv(args.manifest or cfg["paths"]["manifest"], dtype={"target_id": str})

    if not args.index_only:
        todo = manifest[manifest["exists"]]
        if args.split:
            todo = todo[todo["split"].isin(args.split)]
        if args.variants:
            todo = todo[todo["variant"].isin(args.variants)]
        if args.limit:
            todo = todo.groupby(["variant", "split"], group_keys=False).head(args.limit)
        if not args.overwrite:
            todo = todo[[not is_done(processed_dir, v) for v in todo["video_id"]]]

        n_missing = (~manifest["exists"]).sum()
        print(f"{len(todo)} videos to process ({n_missing} manifest entries not on disk)")
        if len(todo):
            build_detector(cfg["preprocess"]["detector"])  # fail fast before starting workers
        counts = {"ok": 0, "no_face": 0, "error": 0}
        workers = args.workers or cfg["preprocess"]["workers"]
        rows = todo.to_dict("records")
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(cfg,)) as pool:
            futures = [pool.submit(_run, r) for r in rows]
            with tqdm(total=len(futures), unit="video") as bar:
                for fut in as_completed(futures):
                    video_id, status, error = fut.result()
                    counts[status] += 1
                    if status == "error":
                        last_line = (error or "").strip().splitlines()[-1:] or [""]
                        tqdm.write(f"[error] {video_id}: {last_line[0]}")
                    bar.set_postfix(counts)
                    bar.update()
        print(f"done: {counts}")

    videos, faces = build_index(processed_dir, manifest)
    print(f"index: {len(videos)} videos, {len(faces)} face crops -> {processed_dir / 'index'}")
    if len(videos):
        print(videos.groupby(["split", "status"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
