"""Face-crop CLIP features for the face-manipulation probe (scripts/faceswap_train.py).

Per video: 16 uniformly spaced frames, the primary face tracked with YuNet (deepfake.ingest.faces, as in the earlier face-swap
phase), a 1.3x square crop at 224 px, and CLIP ViT-L/14 final + multi-layer CLS features (deepfake.tools.clip.embed_clip_ml, the
system's frame features), stored as fp16. Frame decoding and face detection run in CPU worker processes; the GPU only embeds.

  ffpp  all 7 folders of FaceForensics++ c23 (1,000 originals + 6 x 1,000 manipulations)
  df    DeeperForensics-1.0 fakes (11 variants) whose FF++ target video is in the FF++ test split: a cross-dataset test whose
        backgrounds were never seen in training
  ffpp_aug  degraded copies of the FF++ train + val videos (originals + the 4 training methods; FaceShifter stays unseen): a random
        chain of 1-3 degradations per video (DEGRADE; own implementation, whose types overlap DeeperForensics' distortions)
  ffpp_sbi  self-blended pseudo-fakes from the FF++ train originals (self_blend: the face blended with a re-coloured, re-sharpened,
        slightly shifted copy of itself, after Shiohara & Yamasaki, CVPR 2022), half of them also degraded. Flawed on its own:
        only fakes are degraded, so a model learns "degraded = fake" (it flags 91 % of degraded real videos); kept for the record
  ffpp_sbi_clean  the same pseudo-fakes without degradation
  ffpp_testaug  degraded copies of the FF++ TEST videos (originals + all 5 methods): evaluation only, both classes degraded
  reals  the system's real clips (manifest, all splits, all sources but ffpp): train + val are real examples for the +reals
         recipes of scripts/faceswap_train.py; test + test2 give the face check's false-positive rate on everyday footage
         (scripts/eval_face_combined.py)

  python scripts/extract_faces.py ffpp|df|ffpp_aug|ffpp_sbi|ffpp_sbi_clean|ffpp_testaug|reals [LIMIT_PER_VARIANT]   -> data/processed/faceswap/<ds>/<variant>/<clip>.npz (resumable)
"""
import json, os, sys, time, zlib
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

FFPP = Path(os.environ.get("FFPP_ROOT", "data/raw/FaceForensics++_C23"))
DF = Path(os.environ.get("DF_ROOT", "/run/media/nigesh/New Volume/DeeperForensics-1.0"))
OUT = Path("data/processed/faceswap")
K, MARGIN, SIZE, MIN_FACE = 16, 1.3, 224, 40
SEEN = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
_det, _ds = None, None


def ffpp_ids(split):
    return {i for pair in json.loads((FFPP / "splits" / f"{split}.json").read_text()) for i in pair}


def videos(ds):
    if ds == "reals":
        import pandas as pd
        m = pd.read_csv("data/manifest/synthetic.csv"); m = m[(m.label == 0) & (m.source_dataset != "ffpp")]
        return [(s, Path(p)) for s, p in zip(m.source_dataset, m.path)]
    if ds == "ffpp_aug":
        ids = ffpp_ids("train") | ffpp_ids("val")
        return [(v, f) for v in ["original"] + SEEN for f in sorted((FFPP / v).glob("*.mp4")) if f.name[:3] in ids]
    if ds == "ffpp_testaug":
        ids = ffpp_ids("test")
        return [(v, f) for v in ["original"] + SEEN + ["FaceShifter"] for f in sorted((FFPP / v).glob("*.mp4")) if f.name[:3] in ids]
    if ds in ("ffpp_sbi", "ffpp_sbi_clean"):
        return [("sbi", f) for f in sorted((FFPP / "original").glob("*.mp4")) if f.name[:3] in ffpp_ids("train")]
    if ds == "ffpp":
        return [(v.name, f) for v in sorted(FFPP.iterdir()) if v.is_dir() and v.name not in ("csv", "splits") for f in sorted(v.glob("*.mp4"))]
    test = ffpp_ids("test"); root = DF / "manipulated_videos"
    return [(v.name, f) for v in sorted(root.iterdir()) if v.is_dir() for f in sorted(v.glob("*.mp4")) if f.name[:3] in test]


def _init(ds):
    global _det, _ds
    from deepfake.ingest.faces import YuNetDetector
    _det, _ds = YuNetDetector("models/face_detection_yunet_2023mar.onnx"), ds


def _u8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def _jpeg(x, q):
    import cv2
    return cv2.imdecode(cv2.imencode(".jpg", x[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(q)])[1], 1)[:, :, ::-1]


def _resize(x, f):
    import cv2
    h, w = x.shape[:2]
    return cv2.resize(cv2.resize(x, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)


def _blocks(x, s, r):
    x = x.copy(); h, w = x.shape[:2]
    for _ in range(int(4 + 28 * s)):
        b = int(r.integers(8, 33)); y0, x0 = int(r.integers(0, max(1, h - b))), int(r.integers(0, max(1, w - b)))
        x[y0:y0 + b, x0:x0 + b] = r.integers(0, 256, 3)
    return x


def _gauss(x, sigma):
    import cv2
    return cv2.GaussianBlur(x, (0, 0), sigma)


# strength s in [0, 1]; f is the per-video sign/direction draw, r a per-frame rng (noise and blocks change from frame to frame)
DEGRADE = {
    "saturation": lambda x, s, f, r: _u8(x.mean(-1, keepdims=True) + (x - x.mean(-1, keepdims=True)) * (1 + (0.3 + 0.4 * s) * f)),
    "contrast":   lambda x, s, f, r: _u8(x.mean() + (x - x.mean()) * (1 + (0.2 + 0.3 * s) * f)),
    "noise":      lambda x, s, f, r: _u8(x + r.normal(0, 3 + 15 * s, x.shape)),
    "blur":       lambda x, s, f, r: _gauss(x, 0.6 + 2.4 * s),
    "jpeg":       lambda x, s, f, r: _jpeg(x, 70 - 55 * s),
    "resize":     lambda x, s, f, r: _resize(x, 0.7 - 0.45 * s),
    "blocks":     lambda x, s, f, r: _blocks(x, s, r),
}


def degrader(r):
    """A random chain of 1-3 degradations whose kinds and strengths are fixed for the whole video."""
    chain = [(k, r.random(), r.choice([-1, 1])) for k in r.choice(sorted(DEGRADE), int(r.integers(1, 4)), replace=False)]
    return lambda x: _apply(x, chain, r)


def _apply(x, chain, r):
    for k, s, f in chain: x = DEGRADE[k](x, s, f, r)
    return x


def self_blend(x, det, p):
    """Blend the face with a transformed copy of itself (p: per-video parameters) -> a pseudo-fake with a blending boundary
    but no identity change. Simplification of SBI: an ellipse mask from the detection box instead of 81-point landmarks."""
    import cv2
    h, w = x.shape[:2]; bx, by, bw, bh = det[:4]; cx, cy = bx + bw / 2, by + bh / 2
    src = x.astype(np.float32) * p["gain"] + p["bias"]
    src = cv2.GaussianBlur(src, (0, 0), p["soft"]) if p["sharpen"] < 0 else cv2.addWeighted(src, 1 + p["sharpen"], cv2.GaussianBlur(src, (0, 0), 1.0), -p["sharpen"], 0)
    sc = p["scale"]; M = np.float32([[sc, 0, (1 - sc) * cx + p["dx"] * bw], [0, sc, (1 - sc) * cy + p["dy"] * bh]])
    src = cv2.warpAffine(src, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    mask = np.zeros((h, w), np.float32)
    cv2.ellipse(mask, (int(cx), int(cy + 0.05 * bh)), (max(1, int(bw * p["ax"])), max(1, int(bh * p["ay"]))), 0, 0, 360, 1, -1)
    mask = (cv2.GaussianBlur(mask, (0, 0), max(1.0, bw * p["feather"])) * p["alpha"])[..., None]
    return _u8(mask * src + (1 - mask) * x)


def blend_params(r):
    return dict(gain=r.uniform(0.88, 1.12, 3), bias=r.uniform(-12, 12, 3), sharpen=r.uniform(-1, 1), soft=r.uniform(0.5, 1.5),
                scale=r.uniform(0.95, 1.05), dx=r.uniform(-0.03, 0.03), dy=r.uniform(-0.03, 0.03), ax=r.uniform(0.32, 0.48),
                ay=r.uniform(0.42, 0.58), feather=r.uniform(0.02, 0.08), alpha=r.choice([0.5, 0.75, 1.0, 1.0, 1.0]))


def crops(item):
    """(variant, path) -> (variant, path, frame indices, (n, SIZE, SIZE, 3) uint8 crops or None, error)"""
    from deepfake.ingest.faces import primary_face_crops, track_primary_face
    from deepfake.ingest.video import probe, read_frames, uniform_indices
    v, f = item
    try:
        info = probe(f); idx, frames = read_frames(f, uniform_indices(info["n_frames"], K), info["width"], info["height"])
        r = np.random.default_rng(zlib.crc32(f"{_ds}/{v}/{f.name}".encode()))      # reproducible per video
        if _ds in ("ffpp_sbi", "ffpp_sbi_clean"):
            pb = blend_params(r); chosen = track_primary_face([_det.detect(x) for x in frames], min_size=MIN_FACE)
            frames = [self_blend(x, d, pb) if d is not None else x for x, d in zip(frames, chosen)]
        if _ds in ("ffpp_aug", "ffpp_testaug") or (_ds == "ffpp_sbi" and r.random() < 0.5):
            dg = degrader(r); frames = [dg(x) for x in frames]
        kept, c = primary_face_crops(frames, idx, _det, MIN_FACE, MARGIN, SIZE)
        return v, f, kept, c, None
    except Exception as e:
        return v, f, [], None, repr(e)[-300:]


if __name__ == "__main__":
    ds = sys.argv[1]; lim = int(sys.argv[2]) if len(sys.argv) > 2 else None
    todo, per = [], {}
    for v, f in videos(ds):
        per[v] = per.get(v, 0) + 1
        if (lim is None or per[v] <= lim) and not (OUT / ds / v / f"{f.stem}.npz").exists(): todo.append((v, f))
    print(f"{ds}: {len(todo)} videos to extract", flush=True)
    from deepfake.tools.clip import embed_clip_ml
    t0, n, noface = time.time(), 0, 0
    with Pool(5, _init, (ds,)) as pool:
        # batches bound memory: one imap over all videos lets workers outrun the GPU and queue crops without limit (OOM at 7 GB)
        for v, f, idx, c, err in (r for b in range(0, len(todo), 40) for r in pool.imap_unordered(crops, todo[b:b + 40], chunksize=2)):
            n += 1; out = OUT / ds / v / f"{f.stem}.npz"; out.parent.mkdir(parents=True, exist_ok=True)
            if err: print("FAIL", v, f.name, err, flush=True); continue
            if c is None: noface += 1; np.savez(out, frames=np.zeros(0, int), final=np.zeros((0, 768), np.float16), ml=np.zeros((0, 5120), np.float16)); continue
            e, ml = embed_clip_ml(c)
            np.savez(out, frames=np.array(idx), final=e.astype(np.float16), ml=ml.astype(np.float16))
            if n % 200 == 0: print(f"{n}/{len(todo)}  {n / (time.time() - t0):.2f} videos/s  no face: {noface}", flush=True)
    print(f"done {n} videos in {(time.time() - t0) / 60:.1f} min, no face: {noface}", flush=True)
