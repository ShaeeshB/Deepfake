"""Per-deployment-domain threshold calibration (README §6.10).

The fused probability is calibrated on GenVideo-style data. On footage from an unfamiliar real source the false-positive rate
can be far higher (README §6.7), so before deploying on a new kind of footage, score a small sample of known-real clips from that
domain and move the decision threshold so that the expected false-positive rate on that domain is at most `alpha`.

The threshold is a split-conformal quantile of the real clips' logits: with k calibration clips, the decision threshold is the
ceil((k + 1)(1 - alpha))-th smallest logit, which guarantees an expected false-positive rate <= alpha on exchangeable clips from
the same domain (and is infinite, i.e. "never flag", when k is too small for the requested alpha). The fused probability itself is
not changed; the report shows it next to a domain-adjusted probability (the logit shifted so that the threshold maps to 0.5),
to which the usual verdict bands are applied.

  python -m deepfake.cli calibrate --name phone_footage --alpha 0.05 clip1.mp4 clip2.mp4 ...   -> models/calibration/phone_footage.json
  python -m deepfake.cli analyze video.mp4 --calibration phone_footage
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

CAL_DIR = Path("models/calibration")
RECALL_WARN = 0.5      # expected recall below this marks a domain the detector cannot separate (README 6.10: Mixkit 22 %, Pexels 30 %)


def model_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def reference_fakes(model_path, cal_dir=CAL_DIR):
    """The model's fused probabilities on fakes from generators it never saw (models/calibration/reference_<model stem>.json,
    written by scripts/make_calibration_reference.py). They estimate recall at a calibrated threshold. None when the file is
    missing or was made for a different model file (e.g. system2_full saw every generator, so it has no held-out fakes)."""
    p = Path(cal_dir) / f"reference_{Path(model_path).stem}.json"
    if not p.exists(): return None
    ref = json.loads(p.read_text())
    return ref if ref["model_sha256"] == model_sha256(model_path) else None


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def conformal_threshold(real_probs, alpha=0.05):
    """Logit threshold t such that P(score > t) <= alpha for a new real clip from the same domain (split conformal)."""
    z = np.sort(logit(real_probs)); k = len(z)
    r = math.ceil((k + 1) * (1 - alpha))
    return float("inf") if r > k else float(z[r - 1])


def fit(real_probs, alpha=0.05, name="domain", fake_probs=None):
    t = conformal_threshold(real_probs, alpha)
    cal = {"name": name, "alpha": alpha, "n_real": int(len(real_probs)), "logit_threshold": t,
           "prob_threshold": float(1 / (1 + math.exp(-t))) if math.isfinite(t) else 1.0,
           "default_threshold": 0.5, "calibration_fpr_at_0.5": float(np.mean(np.asarray(real_probs) >= 0.5))}
    if fake_probs is not None and len(fake_probs):
        f = logit(fake_probs)
        cal["n_fake"] = int(len(fake_probs)); cal["expected_recall"] = float(np.mean(f > t)); cal["recall_at_0.5"] = float(np.mean(f >= 0))
        if cal["expected_recall"] < RECALL_WARN:
            cal["recall_warning"] = (f"at this threshold the detector is expected to catch only {cal['expected_recall']:.0%} of fakes "
                                     f"(vs {cal['recall_at_0.5']:.0%} at 0.5): it separates real from fake poorly in this domain, "
                                     "so a 'not generated' verdict here means little")
    if not math.isfinite(t):
        cal["warning"] = f"{len(real_probs)} real clips are too few for alpha={alpha}; need at least {math.ceil(1 / alpha) - 1}"
    return cal


def save(cal, cal_dir=CAL_DIR):
    cal_dir = Path(cal_dir); cal_dir.mkdir(parents=True, exist_ok=True)
    p = cal_dir / f"{cal['name']}.json"; p.write_text(json.dumps(cal, indent=1)); return p


def load(name_or_path, cal_dir=CAL_DIR):
    p = Path(name_or_path)
    if not p.suffix: p = Path(cal_dir) / f"{name_or_path}.json"
    return json.loads(p.read_text())


def adjust(prob, cal=None):
    """Domain-adjusted probability: the fused logit shifted so that the domain's calibrated threshold maps to 0.5.
    The report's verdict bands (0.35 / 0.65) are then applied to this value; with no calibration it is the fused probability."""
    if cal is None: return float(prob)
    t = cal["logit_threshold"]
    if not math.isfinite(t): return 0.0
    return float(1 / (1 + math.exp(-(float(logit(prob)) - t))))
