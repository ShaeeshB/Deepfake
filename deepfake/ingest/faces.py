"""Face detection, primary-face tracking across sampled frames, and square face crops.

A detection is a float array ``[x, y, w, h, 5 x (lx, ly), score]`` (15 values) in original
frame coordinates. The five landmarks are right eye, left eye, nose tip, right and left
mouth corners, following YuNet's output order.
"""

from pathlib import Path

import numpy as np
from PIL import Image


class YuNetDetector:
    """OpenCV YuNet detector. Frames are downscaled to ``max_side`` for detection."""

    def __init__(self, model: str | Path, score_threshold=0.6, nms_threshold=0.3, max_side=640, top_k=50):
        try:
            import cv2  # only the detector needs OpenCV
        except ImportError as e:
            raise ImportError("OpenCV is required for face detection: `sudo pacman -S python-opencv` "
                              "(the venv sees system packages) or `pip install opencv-python-headless`") from e

        if not Path(model).is_file():
            raise FileNotFoundError(f"{model} missing; run scripts/download_models.py")
        cv2.setNumThreads(1)  # parallelism comes from worker processes
        self.cv2 = cv2
        self.max_side = max_side
        self.net = cv2.FaceDetectorYN.create(str(model), "", (320, 320), score_threshold, nms_threshold, top_k)

    def detect(self, frame_rgb: np.ndarray) -> np.ndarray:
        h, w = frame_rgb.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        img = frame_rgb[:, :, ::-1]  # RGB -> BGR
        if scale < 1.0:
            img = self.cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=self.cv2.INTER_AREA)
        img = np.ascontiguousarray(img)
        self.net.setInputSize((img.shape[1], img.shape[0]))
        _, faces = self.net.detect(img)
        if faces is None:
            return np.zeros((0, 15), np.float32)
        faces = faces.astype(np.float32)
        faces[:, :14] /= scale
        return faces


def build_detector(det_cfg: dict):
    if det_cfg["backend"] != "yunet":
        raise ValueError(f"unknown detector backend {det_cfg['backend']!r}")
    return YuNetDetector(det_cfg["model"], det_cfg["score_threshold"], det_cfg["nms_threshold"], det_cfg["max_side"])


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return float(inter / union) if union > 0 else 0.0


def track_primary_face(dets: list[np.ndarray], min_size: float = 0, min_iou: float = 0.1) -> list[np.ndarray | None]:
    """Choose one face per frame so the same person is followed through the clip.

    The anchor is the face that is both large and persistent: area x confidence x its summed
    best-overlap with every sampled frame, so a big face that shows up in one frame only
    does not win. From the anchor we walk forwards and backwards picking the detection that
    best overlaps the previous choice; if nothing overlaps (a cut or a detector miss), we
    fall back to the largest face in that frame.
    """
    dets = [d[np.minimum(d[:, 2], d[:, 3]) >= min_size] if len(d) else d for d in dets]
    scored = []
    for f, d in enumerate(dets):
        for i, cand in enumerate(d):
            support = sum(max(iou(cand, box) for box in other) for other in dets if len(other))
            scored.append((cand[2] * cand[3] * cand[14] * support, f, i))
    if not scored:
        return [None] * len(dets)
    _, anchor_f, anchor_i = max(scored)

    chosen: list[np.ndarray | None] = [None] * len(dets)
    chosen[anchor_f] = dets[anchor_f][anchor_i]
    for order in (range(anchor_f + 1, len(dets)), range(anchor_f - 1, -1, -1)):
        prev = chosen[anchor_f]
        for f in order:
            d = dets[f]
            if not len(d):
                continue
            overlaps = [iou(prev, box) for box in d]
            best = int(np.argmax(overlaps))
            if overlaps[best] < min_iou:
                best = int(np.argmax(d[:, 2] * d[:, 3]))
            chosen[f] = prev = d[best]
    return chosen


def square_crop_box(det: np.ndarray, margin: float) -> tuple[int, int, int]:
    """(x0, y0, side) of a square around the face, possibly extending past the frame."""
    x, y, w, h = det[:4]
    side = int(round(max(w, h) * margin))
    cx, cy = x + w / 2, y + h / 2
    return int(round(cx - side / 2)), int(round(cy - side / 2)), side


def crop_face(frame: np.ndarray, det: np.ndarray, margin: float, size: int) -> tuple[Image.Image, tuple[int, int, int]]:
    """Square crop resized to ``size``; regions outside the frame are zero-padded."""
    x0, y0, side = square_crop_box(det, margin)
    h, w = frame.shape[:2]
    canvas = np.zeros((side, side, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + side), min(h, y0 + side)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1]
    img = Image.fromarray(canvas)
    if side != size:
        img = img.resize((size, size), Image.Resampling.LANCZOS if side > size else Image.Resampling.BICUBIC)
    return img, (x0, y0, side)


def primary_face_crops(frames, idx, detector, min_size=40, margin=1.3, size=224):
    """The face-manipulation check's preprocessing (training: scripts/extract_faces.py; inference: deepfake.tools.face):
    the primary face tracked through the frames, square crops at `size`. -> (kept frame indices, (n, size, size, 3) uint8 or None)."""
    chosen = track_primary_face([detector.detect(x) for x in frames], min_size=min_size)
    keep = [(i, np.asarray(crop_face(x, d, margin, size)[0])) for i, x, d in zip(idx, frames, chosen) if d is not None]
    return [i for i, _ in keep], (np.stack([c for _, c in keep]) if keep else None)
