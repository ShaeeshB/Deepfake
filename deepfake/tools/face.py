"""Face-manipulation check (face swaps and re-enactment), separate from the full-generation fusion (README §6.13).

The primary face in 16 uniformly spaced frames of the whole video is cropped (deepfake.ingest.faces.primary_face_crops, the same
preprocessing as training), embedded with the system's frozen CLIP ViT-L/14 multi-layer features, and scored by the linear probe
trained on FaceForensics++ (scripts/faceswap_train.py, recipe aug+sbi0); a video's logit is the mean frame logit, Platt-scaled.
Videos with no face of at least 40 px get p = None: the check does not apply to them. A video is flagged at p >= the model's
threshold, chosen on validation real clips by scripts/faceswap_train.py (+reals recipes).
"""
import os
from pathlib import Path

import joblib
import numpy as np

FACE_MODEL = Path(os.environ.get("DEEPFAKE_FACE_MODEL", "models/faceswap_probe_aug+sbi0.joblib"))
# Models saved before thresholds were stored (aug+sbi0): the lowest P >= 0.5 flagging at most 2 % of the 665 validation real
# clips (scripts/faceswap_train.pick_threshold; 0.848 -> 0.85). The +reals model has its own but learned "FF++-style face = fake"
# (README §6.13), so it is not the default.
DEFAULT_THRESHOLD = 0.85
DETECTOR = "models/face_detection_yunet_2023mar.onnx"
MIN_FACE = 40


class FaceCheck:
    def __init__(self, path=None):
        self.path = str(path or FACE_MODEL)
        m = joblib.load(self.path); self.pipe, self.platt, self.meta = m["pipe"], m["platt"], m
        self.threshold = float(m.get("threshold", DEFAULT_THRESHOLD))
        from deepfake.ingest.faces import YuNetDetector
        self.det = YuNetDetector(DETECTOR)

    def prob(self, feats):
        """(n, D) frame features -> P(face-manipulated), the training-time scoring (faceswap_train.logits + Platt)."""
        z = self.pipe.decision_function(np.asarray(feats, np.float32)).mean()
        return float(self.platt.predict_proba([[z]])[0, 1])

    def __call__(self, path):
        from deepfake.ingest.faces import primary_face_crops
        from deepfake.ingest.video import probe, read_frames, uniform_indices
        from deepfake.tools.clip import embed_clip_ml
        info = probe(path); idx, frames = read_frames(path, uniform_indices(info["n_frames"], self.meta["frames"]), info["width"], info["height"])
        kept, crops = primary_face_crops(frames, idx, self.det, MIN_FACE, self.meta["margin"], self.meta["size"])
        if crops is None: return dict(p=None, faces=0, frames=len(idx), threshold=self.threshold, model=Path(self.path).name)
        final, ml = embed_clip_ml(crops)
        x = {"ml": ml, "final": final, "both": np.c_[ml, final]}[self.meta["feature"]].astype(np.float16)   # stored as fp16 in training
        return dict(p=round(self.prob(x), 4), faces=len(kept), frames=len(idx), threshold=self.threshold, model=Path(self.path).name)
