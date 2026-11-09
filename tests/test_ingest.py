import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from deepfake.config import load_config
from deepfake.ingest.faces import crop_face, iou, square_crop_box, track_primary_face
from deepfake.ingest.pipeline import build_index, is_done, process_video
from deepfake.ingest.video import probe, read_frames, uniform_indices


def det(x, y, w, h, score=0.9):
    return np.array([x, y, w, h] + [0] * 10 + [score], np.float32)


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """50-frame 320x240 test pattern with a sine audio track."""
    path = tmp_path_factory.mktemp("vid") / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=2",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)],
                   check=True)
    return path


def test_uniform_indices():
    assert uniform_indices(0, 8) == []
    assert uniform_indices(5, 8) == [0, 1, 2, 3, 4]
    idx = uniform_indices(300, 32)
    assert len(idx) == 32 and idx[0] == 0 and idx[-1] == 299


def test_probe_and_read_frames(video):
    info = probe(video)
    assert (info["width"], info["height"], info["n_frames"]) == (320, 240, 50)
    assert info["has_audio"] and info["fps"] == 25
    got, frames = read_frames(video, [0, 10, 49], 320, 240)
    assert got == [0, 10, 49] and frames[0].shape == (240, 320, 3)
    assert not np.array_equal(frames[0], frames[1])  # testsrc changes every frame


def test_read_frames_drops_indices_past_end(video):
    got, frames = read_frames(video, [0, 49, 60], 320, 240)
    assert got == [0, 49] and len(frames) == 2


def test_iou():
    assert iou(det(0, 0, 10, 10), det(0, 0, 10, 10)) == pytest.approx(1)
    assert iou(det(0, 0, 10, 10), det(20, 20, 10, 10)) == 0
    assert iou(det(0, 0, 10, 10), det(5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_track_ignores_briefly_visible_bigger_face():
    """Main subject drifts right; a larger face appears in one frame only and must not be picked."""
    main = [det(100 + 5 * i, 100, 80, 80) for i in range(4)]
    frames = [np.stack([main[0]]), np.stack([main[1]]),
              np.stack([main[2], det(400, 50, 90, 90)]), np.zeros((0, 15), np.float32)]
    chosen = track_primary_face(frames)
    assert [c[0] for c in chosen[:3]] == [100, 105, 110]
    assert chosen[3] is None


def test_track_falls_back_to_largest_after_cut():
    frames = [np.stack([det(0, 0, 50, 50)]), np.stack([det(0, 0, 50, 50)]),
              np.stack([det(200, 200, 40, 40), det(300, 300, 60, 60)])]
    assert track_primary_face(frames)[2][0] == 300


def test_track_respects_min_size():
    assert track_primary_face([np.stack([det(0, 0, 20, 20)])], min_size=40) == [None]


def test_crop_face_pads_out_of_frame():
    frame = np.full((100, 100, 3), 255, np.uint8)
    d = det(-10, -10, 40, 40)
    assert square_crop_box(d, 1.0) == (-10, -10, 40)
    img, box = crop_face(frame, d, 1.0, 64)
    arr = np.asarray(img)
    assert img.size == (64, 64) and box == (-10, -10, 40)
    assert arr[0, 0].sum() == 0 and arr[-1, -1].sum() == 255 * 3


class StubDetector:
    """Returns one fixed 'face' in the middle of the frame."""

    def detect(self, frame):
        h, w = frame.shape[:2]
        return np.stack([det(w / 2 - 50, h / 2 - 50, 100, 100)])


def test_process_video_end_to_end(video, tmp_path):
    cfg = load_config()
    cfg["preprocess"]["frames_per_video"] = 8
    row = {"video_id": "test/clip", "abs_path": str(video), "label": 1, "split": "train", "variant": "unit"}
    meta = process_video(row, cfg, StubDetector(), tmp_path)

    assert meta["status"] == "ok" and meta["n_faces"] == 8, meta.get("error")
    assert len(list((tmp_path / "faces/test/clip").glob("*.png"))) == 8
    assert (tmp_path / "audio/test/clip.wav").is_file()
    assert json.loads((tmp_path / "meta/test/clip.json").read_text())["frames"][0]["crop_box"] == [95, 55, 130]
    assert is_done(tmp_path, "test/clip")

    manifest = pd.DataFrame([{**row, "dataset": "unit", "target_id": None, "actor": None,
                              "distortions": None, "max_distortion_level": 0}])
    videos, faces = build_index(tmp_path, manifest)
    assert len(videos) == 1 and len(faces) == 8
    assert (tmp_path / faces.iloc[0]["crop_path"]).is_file()


def test_process_video_records_errors(tmp_path):
    cfg = load_config()
    row = {"video_id": "bad", "abs_path": str(tmp_path / "nope.mp4"), "label": 0, "split": "val", "variant": "unit"}
    meta = process_video(row, cfg, StubDetector(), tmp_path)
    assert meta["status"] == "error" and "nope.mp4" in meta["error"]
    assert not is_done(tmp_path, "bad")
