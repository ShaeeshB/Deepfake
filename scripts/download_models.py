"""Download model weights needed by preprocessing (YuNet face detector, ~230 KB).

    python scripts/download_models.py
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepfake.config import load_config  # noqa: E402

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def main():
    dest = load_config()["preprocess"]["detector"]["model"]
    if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == YUNET_SHA256:
        print(f"already present: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(YUNET_URL, tmp)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if digest != YUNET_SHA256:
        tmp.unlink()
        sys.exit(f"checksum mismatch for {YUNET_URL}: {digest}")
    tmp.rename(dest)
    print(f"saved {dest}")


if __name__ == "__main__":
    main()
