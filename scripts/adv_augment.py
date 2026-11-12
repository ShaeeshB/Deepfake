"""Adversarial training copies (README §8, limitation 4): PGD-attacked versions of training clips, stored like the other
augmented copies (data/features/v2/augml_adv/chunk_*.npz: row_idx, valid, clip, ml) and used with USE_AUG_ADV=1.

The attack is the white-box PGD of scripts/adversarial.py (frozen CLIP ViT-L/14 + the differentiable tools, 10 steps) against the
model in DEEPFAKE_MODEL (default models/system2.joblib), on the 16 normalised frames of the first window. Generated training clips
are pushed towards "real" and real training clips towards "fake", with eps drawn from {2, 4, 8}/255. Rows: training rows of the
generators the v1.0 protocol trains on (Sora 2, Veo 3, Latte and Wan 2 are never used) and real training rows, MD5(video_id) odd and
(MD5 >> 8) % 3 == 2, i.e. disjoint from every other augmented set; a fixed random subset of N per class.

  python scripts/adv_augment.py [N_PER_CLASS=200]      (resumable, 50 clips per chunk)
"""
import hashlib, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch

from deepfake.ingest.normalize import load_frames
from deepfake.tools import clip as clipmod
from deepfake.tools.suite2 import Suite2
from scripts.adversarial import Surrogate, pgd

HELD = ("Sora2", "Veo3", "Latte", "Wan2"); OUT = Path("data/features/v2/augml_adv"); CHUNK = 50


def rows(df, n):
    h = lambda v: int(hashlib.md5(v.encode()).hexdigest(), 16)
    ok = np.array([h(v) % 2 == 1 and (h(v) >> 8) % 3 == 2 for v in df.video_id])
    fake = np.where(ok & (df.label == 1) & ~df.split.isin(["test", "ext_test"]) & ~df.generator.isin(HELD))[0]
    real = np.where(ok & (df.label == 0) & (df.split == "train"))[0]
    rng = np.random.default_rng(17)
    return np.sort(np.concatenate([rng.choice(fake, min(n, len(fake)), replace=False), rng.choice(real, min(n, len(real)), replace=False)]))


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    df = pd.read_csv("data/manifest/synthetic.csv"); sub = rows(df, n); OUT.mkdir(parents=True, exist_ok=True)
    suite = Suite2(); sur = Surrogate(suite); torch.manual_seed(0)
    print("adversarial copies:", len(sub), "rows", dict(zip(*np.unique(df.label.values[sub], return_counts=True))), flush=True)
    for c0 in range(0, len(sub), CHUNK):
        f = OUT / f"chunk_{c0 // CHUNK:04d}.npz"
        if f.exists(): continue
        ri = sub[c0:c0 + CHUNK]; C, M, V = [], [], []
        for i in ri:
            fr, nf = load_frames(df.path.iloc[i], 0.0)
            if nf < 12: C.append(np.zeros((16, 768), np.float16)); M.append(np.zeros((16, 5120), np.float16)); V.append(False); continue
            h = int(hashlib.md5(df.video_id.iloc[i].encode()).hexdigest(), 16); eps = (2, 4, 8)[(h >> 16) % 3] / 255
            adv = pgd(sur, fr, eps, -1 if df.label.iloc[i] == 1 else +1)
            e, ml = clipmod.embed_clip_ml(adv); C.append(e.astype(np.float16)); M.append(ml.astype(np.float16)); V.append(True)
        np.savez(f, row_idx=ri, valid=np.array(V), clip=np.stack(C), ml=np.stack(M)); print("wrote", f.name, len(ri), flush=True)
