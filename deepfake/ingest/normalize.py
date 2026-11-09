"""Shortcut-controlled frame extraction: every clip, real or fake, goes through the same pipeline.

16 frames at a fixed 8 fps from t=0 (first 2 s), centre square crop, area-resize to 256, then a
common JPEG round trip. Removes fps / resolution / aspect-ratio / codec cues. Short clips repeat their last frame.
"""
import subprocess

import cv2
import numpy as np

N, SIZE, FPS, JPEG_Q = 16, 256, 8, 80


def load_frames(path: str, start: float = 0.0) -> tuple[np.ndarray, int]:
    vf = f"fps={FPS},crop='min(iw,ih)':'min(iw,ih)',scale={SIZE}:{SIZE}:flags=area"
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-i", path, "-an", "-vf", vf, "-frames:v", str(N),
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
    a = np.frombuffer(p.stdout, np.uint8)
    n = len(a) // (SIZE * SIZE * 3)
    if n == 0:
        return np.zeros((N, SIZE, SIZE, 3), np.uint8), 0
    a = a[: n * SIZE * SIZE * 3].reshape(n, SIZE, SIZE, 3)
    if n < N:
        a = np.concatenate([a, np.repeat(a[-1:], N - n, 0)])
    out = np.empty_like(a)
    for i, f in enumerate(a):
        ok, buf = cv2.imencode(".jpg", f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
        out[i] = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
    return out, n
