from pathlib import Path

import numpy as np, pytest, torch

from deepfake.report.generator import face_line
from deepfake.tools.face import FACE_MODEL

ROOT, FEAT = Path("data/raw/FaceForensics++_C23"), Path("data/processed/faceswap/ffpp")
need = pytest.mark.skipif(not (torch.cuda.is_available() and FACE_MODEL.exists() and FEAT.exists()), reason="needs CUDA, the face model and FF++")


@need
@pytest.mark.parametrize("clip", ["original/000.mp4", "Deepfakes/000_003.mp4"])
def test_inference_matches_training_features(clip):
    # the deployed check must score a raw video exactly as training scored its extracted features (same crops, same CLIP features)
    from deepfake.tools.face import FaceCheck
    fc = FaceCheck(); r = fc(str(ROOT / clip))
    z = np.load(FEAT / clip.replace(".mp4", ".npz"))
    assert r["faces"] == len(z["ml"]) and r["p"] == pytest.approx(fc.prob(z["ml"]), abs=2e-3)


def test_face_line():
    assert face_line(dict(p=None, faces=0, frames=16)).startswith("not applicable")
    assert face_line(dict(p=0.9, faces=16, frames=16)).startswith("likely face-manipulated")
    assert face_line(dict(p=0.1, faces=16, frames=16)).startswith("no strong evidence")
    assert face_line(dict(p=0.8, faces=16, frames=16, threshold=0.9)).startswith("no strong evidence")
