"""Second-generation tool system: two backbones (CLIP ViT-L/14, DINOv2-B/14), multi-window scoring, recompression-augmented
training rows. Tools keep the common interface; a video's score is the mean logit over its valid windows."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from deepfake.tools import temporal_head

TOOLS = {"clip_univfd": ("clip", "mean"), "synth_video": ("clip", "stats"), "temporal_head": ("clip", "head"),
         "dino_univfd": ("dino", "mean"), "dino_synth": ("dino", "stats"), "dino_head": ("dino", "head"),
         "ml_univfd": ("ml", "mean"), "ml_head": ("ml", "head"),
         "temporal": ("hand", "temporal"), "frequency": ("hand", "freq")}
import os
USE_DINO = os.environ.get("TOOLSET") == "all"     # DINOv2 tools did not help (see README); excluded unless TOOLSET=all
CANDIDATES = tuple(t for t in TOOLS if USE_DINO or not t.startswith("dino"))
# Deployed set (edited after evaluation; see README for the rationale)
BASE = ("clip_univfd", "synth_video", "ml_univfd")
OPTIONAL = ("temporal_head", "ml_head", "temporal", "frequency")
ALL = BASE + OPTIONAL
V1_TOOLS = ("clip_univfd", "synth_video", "temporal_head", "temporal", "frequency")     # the first system, for comparison
WINDOWS = ("w0", "w2", "w4")
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))


def _l2(x):
    x = x.astype(np.float32); return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def _cached(root, name, sources, shape, fill):
    """Normalised feature bank as a read-only memory map, built once into data/features/cache/<name>-<key>.npy.
    The key hashes the source chunk files (name, size, mtime) and the shape, so appending data rebuilds it. Memory-mapped banks
    live in the reclaimable page cache instead of anonymous memory: on 15 GB with ~21k clips the in-RAM banks (~6 GB) plus
    training pushed the run into swap. fill(out) writes the array in place."""
    import hashlib
    sig = "|".join(f"{f.name}:{f.stat().st_size}:{f.stat().st_mtime_ns}" for f in sources) + f"|{shape}"
    cdir = Path(root, "cache"); cdir.mkdir(exist_ok=True); f = cdir / f"{name}-{hashlib.sha1(sig.encode()).hexdigest()[:12]}.npy"
    if not f.exists():
        for old in cdir.glob(f"{name}-*.npy"): old.unlink()
        tmp = f.with_suffix(".tmp.npy"); out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=shape)
        fill(out); out.flush(); del out; tmp.rename(f)
    return np.load(f, mmap_mode="r")


class Data:
    """Aligned arrays for every manifest row. bank[backbone][window] -> (N,16,768) fp16 L2-normalised; valid[window] -> (N,) bool."""
    def __init__(self, root="data/features"):
        self.df = pd.read_csv("data/manifest/synthetic.csv"); N = len(self.df)
        self.y = self.df.label.values.astype(int); self.gen = self.df.generator.values; self.sp = self.df.split.values
        ch = [np.load(f, allow_pickle=True) for f in sorted(Path(root, "ViT-L-14").glob("chunk_*.npz"))]
        cat = lambda k: np.concatenate([c[k] for c in ch])
        self.hand = dict(temporal=cat("temporal"), freq=cat("freq"))
        z = lambda: np.zeros((N, 16, 768), np.float16)
        self.bank = {"clip": {"w0": _l2(cat("emb")).astype(np.float16)}, "dino": {}}
        self.valid = {"w0": np.ones(N, bool)}
        import os
        for w in ("w0", "w2", "w4", "aug"):
            if w == "aug": continue      # superseded by v2/augml (loaded below); the old partial DINO-only extraction is unused
            if w == "w4" and not os.environ.get("USE_W4"): continue
            d = Path(root, "v2", w)
            if not d.exists() or not list(d.glob("chunk_*.npz")): continue
            files = sorted(d.glob("chunk_*.npz")); D, V = (z() if USE_DINO else None), np.zeros(N, bool)
            for f in files:
                c = np.load(f); ri = c["row_idx"]; ok = c["valid"]
                if USE_DINO: D[ri[ok]] = _l2(c["dino"][ok]).astype(np.float16)
                V[ri] = ok if w != "w0" else V[ri] | True
            if USE_DINO: self.bank["dino"][w] = D
            if w != "w0":
                def fill(out, files=files):
                    for f in files:
                        c = np.load(f); ri, ok = c["row_idx"], c["valid"]
                        if len(c["clip"]): out[ri[ok]] = _l2(c["clip"][ok]).astype(np.float16)
                self.bank["clip"][w] = _cached(root, f"clip_{w}", files, (N, 16, 768), fill)
            self.valid[w] = V
        mld = Path(root, "v2", "ml")
        if mld.exists() and len(list(mld.glob("chunk_*.npz"))) == len(list(Path(root, "ViT-L-14").glob("chunk_*.npz"))):
            mfiles = sorted(mld.glob("chunk_*.npz"))
            def fill_ml(out):
                for f in mfiles:
                    c = np.load(f); x = c["ml"].astype(np.float32).reshape(len(c["ml"]), 16, 5, 1024)
                    out[c["row_idx"]] = (x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)).reshape(len(x), 16, 5120).astype(np.float16)
            self.bank["ml"] = {"w0": _cached(root, "ml_w0", mfiles, (N, 16, 5120), fill_ml)}
        self.windows = [w for w in WINDOWS if w in self.bank["clip"]]
        # recompression / resampling-augmented training copies (compact: only the augmented rows are stored)
        self.augX, self.augpos, self.aug = {}, np.full(N, -1), False
        dirs = [Path(root, "v2", "augml")] + ([Path(root, "v2", "augml_noise")] if os.environ.get("USE_AUG_NOISE") else []) \
            + ([Path(root, "v2", "augml_real")] if os.environ.get("USE_AUG_REAL") else []) \
            + ([Path(root, "v2", "augml_style")] if os.environ.get("USE_AUG_STYLE") else []) \
            + ([Path(root, "v2", "augml_adv")] if os.environ.get("USE_AUG_ADV") else [])
        files = [f for ad in dirs if ad.exists() for f in sorted(ad.glob("chunk_*.npz"))]   # row sets are disjoint across dirs
        if os.environ.get("USE_AUG") and files:
            ri_all = []
            for f in files:
                c = np.load(f); ri_all.append(c["row_idx"][c["valid"]])
            ri_all = np.concatenate(ri_all); tag = "aug" + ("_noise" if os.environ.get("USE_AUG_NOISE") else "") + ("_real" if os.environ.get("USE_AUG_REAL") else "") + ("_style" if os.environ.get("USE_AUG_STYLE") else "") + ("_adv" if os.environ.get("USE_AUG_ADV") else "")
            def fill_aug(out, key):
                k = 0
                for f in files:
                    c = np.load(f); ok = c["valid"]; n = int(ok.sum())
                    if key == "clip": out[k:k + n] = _l2(c["clip"][ok]).astype(np.float16)
                    else:
                        x = c["ml"][ok].astype(np.float32).reshape(-1, 16, 5, 1024)
                        out[k:k + n] = (x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)).reshape(-1, 16, 5120).astype(np.float16)
                    k += n
            self.augX = {"clip": _cached(root, f"{tag}_clip", files, (len(ri_all), 16, 768), lambda o: fill_aug(o, "clip")),
                         "ml": _cached(root, f"{tag}_ml", files, (len(ri_all), 16, 5120), lambda o: fill_aug(o, "ml"))}
            self.augpos[ri_all] = np.arange(len(ri_all)); self.aug = True
            self.valid["aug"] = self.augpos >= 0
        self.mean_clip = _l2(self.bank["clip"]["w0"].astype(np.float32).mean(1))


def _feat(kind, X):
    """Memory-safe: never materialise a float32 copy of the whole (n,16,D) array (the 5120-d multi-layer features are 2.6 GB)."""
    if kind == "mean": return X.mean(1, dtype=np.float32)
    out = []
    for i in range(0, len(X), 1024):
        x = X[i:i + 1024].astype(np.float32); sim = (x[:, 1:] * x[:, :-1]).sum(-1)
        out.append(np.concatenate([x.mean(1), x.std(1), sim.mean(1, keepdims=True), sim.std(1, keepdims=True), sim.min(1, keepdims=True)], 1))
    return np.concatenate(out)


def _row_chunks(d, b, tr, use_aug=True, step=2048):
    """Training sequences for backbone b over video indices tr: all valid clean windows (+ augmented copies), yielded as
    (X chunk, y chunk) so the full (n,16,D) training array is never materialised on the host (with augmentation the 5120-d
    multi-layer rows are ~2.3 GB and the build OOM-killed the run on a 15 GB machine). Order matches the old _rows exactly."""
    parts = []                                            # (source array, row indices into it, labels)
    for w in [w for w in d.windows if w in d.bank[b]]:
        idx = tr[d.valid[w][tr]]; parts.append((d.bank[b][w], idx, d.y[idx]))
    if use_aug and d.aug and b in d.augX:
        idx = tr[d.augpos[tr] >= 0]; parts.append((d.augX[b], d.augpos[idx], d.y[idx]))
    for arr, idx, lab in parts:
        for k in range(0, len(idx), step):
            yield arr[idx[k:k + step]], lab[k:k + step]


def _n_rows(d, b, tr, use_aug=True):
    n = sum(int(d.valid[w][tr].sum()) for w in d.windows if w in d.bank[b])
    return n + (int((d.augpos[tr] >= 0).sum()) if use_aug and d.aug and b in d.augX else 0)


def disk_tensor(shape, dtype=np.float16):
    """A CPU tensor backed by an unlinked temporary file: its pages live in the page cache, which the kernel can drop under memory
    pressure (pinned RAM, ~5 GB here, cannot be reclaimed and got the run OOM-killed next to a browser and an editor)."""
    import tempfile
    with tempfile.TemporaryFile(dir="runs") as f:          # the mapping keeps the data alive after the file object closes
        return torch.from_numpy(np.memmap(f, dtype=dtype, mode="w+", shape=shape))


class Fitted:
    def __init__(self, d, name, tr, seed, use_aug=True):
        self.d, self.name = d, name
        b, kind = TOOLS[name]; self.b, self.kind = b, kind
        if b == "hand":
            Xh = d.hand[kind][tr]
            self.m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced")).fit(Xh, d.y[tr])
        else:
            if kind == "head":                    # rows stay on the host; train() copies each batch to the GPU (fits beside other GPU users)
                ys, o, Xg = [], 0, None
                for x, yc in _row_chunks(d, b, tr, use_aug):
                    if Xg is None:                # preallocate once (a torch.cat would briefly need 2x VRAM)
                        n = _n_rows(d, b, tr, use_aug); Xg = disk_tensor((n,) + x.shape[1:])
                    Xg[o:o + len(x)] = torch.from_numpy(x); o += len(x); ys.append(yc)
                y = np.concatenate(ys)
                self.m = temporal_head.train(Xg, torch.from_numpy(y).cuda(), seed); del Xg; torch.cuda.empty_cache()
            else:                                 # only the per-row features are kept on the host
                fs, ys = zip(*((_feat(kind, x), y) for x, y in _row_chunks(d, b, tr, use_aug)))
                F, y = np.concatenate(fs), np.concatenate(ys); del fs
                if kind == "stats":
                    self.m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.3,
                                                reg_lambda=5, class_weight="balanced", verbose=-1, random_state=seed, n_jobs=8).fit(F, y)
                else:
                    self.m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced")).fit(F, y)

    def window_prob(self, X):
        if self.kind == "head": return temporal_head.predict(self.m, X)
        return self.m.predict_proba(_feat(self.kind, X))[:, 1]

    def predict(self, pr, windows=None):
        """Video-level probability: mean logit over valid clean windows (hand-crafted tools use the first window only)."""
        d = self.d; windows = windows or d.windows
        if self.b == "hand": return self.m.predict_proba(d.hand[self.kind][pr])[:, 1]
        acc, cnt = np.zeros(len(pr)), np.zeros(len(pr))
        for w in [w for w in windows if w in d.bank[self.b]]:
            m = d.valid[w][pr]
            if m.any():
                acc[m] += logit(self.window_prob(d.bank[self.b][w][pr[m]])); cnt[m] += 1
        return 1 / (1 + np.exp(-acc / np.maximum(cnt, 1)))
