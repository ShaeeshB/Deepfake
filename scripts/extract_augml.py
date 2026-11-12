"""Recompression / resampling-augmented training copies with BOTH final CLIP embeddings and multi-layer CLIP features.

For a deterministic 50 % subset of the training rows (non-test fakes + train reals) the first 2.6 s is degraded with one of six
perturbation families (random strength per clip), then run through the normal pipeline and CLIP (final + blocks 8/12/16/20/24).
Output: data/features/v2/augml/chunk_*.npz  (row_idx, valid, clip (n,16,768), ml (n,16,5120)), resumable.
The six families: H.264 compression, stronger H.264, downscale, crop, double compression, and low-resolution resample
(down then up), which mimics native low-resolution generators. Blur and noise are deliberately NOT used, so the robustness test
keeps two held-out perturbation types.
"""
import hashlib, subprocess, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from deepfake.ingest.normalize import load_frames

LAYERS = [7, 11, 15, 19, 23]


VARIANT = sys.argv[1] if len(sys.argv) > 1 else "base"      # "base" (six families above), "noise", "real" or "style" (see perturbation):
# "real" = the six base families applied to the new-source real training clips (real2 + real3), which "base" never covered;
# it targets the false alarms on polished real footage and their sensitivity to re-encoding (README 6.7, 6.8).


def perturbation(vid: str):
    h = int(hashlib.md5(vid.encode()).hexdigest(), 16); rng = np.random.default_rng(h % (2 ** 32)); k = h % 6
    x264 = lambda crf: ["-c:v", "libx264", "-crf", str(int(crf))]
    if VARIANT == "style":       # colour grading / sharpening / vignette ("polish"), then H.264 from light to very heavy (README §8, limits 1, 2, 7)
        u = lambda a, b: float(rng.uniform(a, b)); f = [f"eq=contrast={u(0.85, 1.3):.2f}:saturation={u(0.7, 1.5):.2f}:brightness={u(-0.06, 0.06):.3f}:gamma={u(0.85, 1.15):.2f}"]
        if rng.random() < 0.5: f.append(f"unsharp=5:5:{u(0.4, 1.5):.2f}:5:5:0")
        if rng.random() < 0.35: f.append(f"colorbalance=rs={u(-0.1, 0.1):.2f}:bs={u(-0.1, 0.1):.2f}:rh={u(-0.1, 0.1):.2f}:bh={u(-0.1, 0.1):.2f}")
        if rng.random() < 0.25: f.append(f"vignette=PI/{u(4, 6):.2f}")
        crf = rng.integers(36, 46) if rng.random() < 1 / 3 else rng.integers(18, 36)
        return ["-vf", ",".join(f), *x264(crf)]
    if VARIANT == "noise":       # mild sensor-style noise (spatial, or spatio-temporal) then a light H.264 encode
        return ["-vf", f"noise=alls={int(rng.integers(4, 15))}:allf={'t' if rng.random() < 0.5 else 'p'}", *x264(rng.integers(18, 29))]
    ev = lambda f: f"trunc(iw*{f}/2)*2:trunc(ih*{f}/2)*2"          # even dimensions
    if k == 0: return x264(rng.integers(24, 32))
    if k == 1: return x264(rng.integers(32, 39))
    if k == 2: return ["-vf", f"scale={ev(rng.uniform(0.4, 0.75))}", *x264(rng.integers(18, 26))]
    if k == 3: return ["-vf", f"crop={ev(rng.uniform(0.7, 0.9))}", *x264(rng.integers(18, 26))]
    if k == 4: return ["-vf", f"scale={ev(rng.uniform(0.3, 0.5))}", *x264(rng.integers(26, 34))]
    f = rng.uniform(0.4, 0.8)                                       # low-resolution resample: down, then back up
    return ["-vf", f"scale={ev(f)},scale=iw/{f:.3f}:ih/{f:.3f}:flags=bicubic,scale=trunc(iw/2)*2:trunc(ih/2)*2", *x264(rng.integers(18, 26))]


class DS(Dataset):
    def __init__(self, paths, ids): self.paths, self.ids = paths, ids
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
            dst = Path(td) / "v.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-t", "2.6", "-i", self.paths[i], "-an", *perturbation(self.ids[i]), "-preset", "veryfast",
                            "-pix_fmt", "yuv420p", str(dst)], capture_output=True)
            fr, n = load_frames(str(dst), 0.0) if dst.exists() else (np.zeros((16, 256, 256, 3), np.uint8), 0)
        return torch.from_numpy(fr), n


REAL2 = ("pexels", "hmdb51", "ssv2"); REAL3 = ("epic", "charades", "mixkit", "dashcam", "davis"); LATER = REAL3 + ("genvidbench",)


def aug_rows(df, variant):
    """Manifest rows that get an augmented copy, frozen so that re-running never shifts existing chunks:
    base  = training rows with MD5(video_id) even, excluding every real source appended after it was extracted (real2, real3);
    noise = training rows with MD5 odd and (MD5 >> 8) % 3 == 0 (disjoint from base), excluding the sources appended later
            (real3 sources and GenVidBench / ModelScope clips)."""
    train = ((df.label == 1) & ~df.split.isin(["test", "ext_test"])) | ((df.label == 0) & (df.split == "train"))
    if variant == "style":                                      # every training row (both classes, every real source), MD5 odd and
        rows = np.where(train)[0]                               # (MD5 >> 8) % 3 == 1: disjoint from base, noise and real
        hs = {i: int(hashlib.md5(df.video_id.values[i].encode()).hexdigest(), 16) for i in rows}
        return np.array([i for i, h in hs.items() if h % 2 == 1 and (h >> 8) % 3 == 1], dtype=int)
    if variant == "real":                                       # new-source real training clips, MD5 even (50 %)
        rows = np.where((df.label == 0) & (df.split == "train") & df.source_dataset.isin(REAL2 + REAL3))[0]
        return np.array([i for i in rows if int(hashlib.md5(df.video_id.values[i].encode()).hexdigest(), 16) % 2 == 0], dtype=int)
    train &= ~df.source_dataset.isin(LATER + (REAL2 if variant != "noise" else ()))
    hs = {i: int(hashlib.md5(df.video_id.values[i].encode()).hexdigest(), 16) for i in np.where(train)[0]}
    if variant == "noise": return np.array([i for i, h in hs.items() if h % 2 == 1 and (h >> 8) % 3 == 0], dtype=int)
    return np.array([i for i, h in hs.items() if h % 2 == 0], dtype=int)


def main():
    import open_clip
    m, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai"); m = m.half().cuda().eval()
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda").view(1, 3, 1, 1)
    grab = {}
    for L in LAYERS: m.visual.transformer.resblocks[L].register_forward_hook(lambda mod, i, o, L=L: grab.__setitem__(L, o))
    df = pd.read_csv("data/manifest/synthetic.csv")
    sub = aug_rows(df, VARIANT); out = Path({"noise": "data/features/v2/augml_noise", "real": "data/features/v2/augml_real", "style": "data/features/v2/augml_style"}.get(VARIANT, "data/features/v2/augml"))
    print("variant", VARIANT, "augmented rows:", len(sub), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for c0 in range(0, len(sub), 400):
        f = out / f"chunk_{c0 // 400:04d}.npz"
        if f.exists(): continue
        ri = sub[c0:c0 + 400]; C, M, V = [], [], []
        for fr, n in tqdm(DataLoader(DS(df.path.values[ri].tolist(), df.video_id.values[ri].tolist()), batch_size=8, num_workers=10), desc=f.name):
            b = fr.shape[0]; ok = (n >= 12).numpy()
            x = fr.cuda().flatten(0, 1).permute(0, 3, 1, 2).float() / 255
            x = torch.nn.functional.interpolate(x, size=224, mode="bicubic", antialias=True, align_corners=False)
            with torch.no_grad():
                e = m.encode_image(((x - mean) / std).half()).float()
                ml = torch.cat([grab[L][:, 0].float() for L in LAYERS], -1)
            C.append(e.view(b, 16, -1).cpu().numpy().astype(np.float16)); M.append(ml.view(b, 16, -1).cpu().numpy().astype(np.float16)); V.append(ok)
        np.savez(f, row_idx=ri, valid=np.concatenate(V), clip=np.concatenate(C), ml=np.concatenate(M))


if __name__ == "__main__":
    main()
