"""Add the non-GenVideo real clips (scripts/eval_real2.py) to the training manifest and feature banks.

Rows are APPENDED to data/manifest/synthetic.csv (existing row indices and chunks are untouched), with
  source_dataset = pexels | hmdb51 | ssv2,  label 0,  split = train | test2   (50 / 50 per source, MD5 of the path)
"test2" is deliberately not "test": every existing protocol keeps its GenVideo-only test reals, so old and new numbers stay
comparable, while new-source false-positive rates are measured on the test2 half only (eval_real2.py summary --heldout).
Only the clips already scored by eval_real2.py are used (up to 1,000 per source).

Features are written exactly like the existing extractors (same normalisation, same CLIP preprocessing):
  data/features/ViT-L-14/chunk_0030..   video_id, emb, temporal, freq, n_frames   (rows in manifest order)
  data/features/v2/ml/chunk_0030..      row_idx, ml
  data/features/v2/w0/chunk_0030..      row_idx, valid (n >= 1), clip (empty), dino (zeros: DINOv2 is unused)
  data/features/v2/w2/chunk_0030..      row_idx, valid (n >= 12 at 2 s), clip, dino (zeros)

  python scripts/extract_real2.py
"""
import hashlib, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from deepfake.ingest.normalize import load_frames
from deepfake.tools.handcrafted import frequency_stats, temporal_stats

LAYERS = [7, 11, 15, 19, 23]; CHUNK = 500; MAN = Path("data/manifest/synthetic.csv")


class DS(Dataset):
    def __init__(self, paths): self.p = paths
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        fr, n = load_frames(self.p[i], 0.0); fr2, n2 = load_frames(self.p[i], 2.0)
        t = temporal_stats(fr) if n >= 2 else np.zeros(10, np.float32)
        return torch.from_numpy(fr), torch.from_numpy(fr2), torch.from_numpy(t), torch.from_numpy(frequency_stats(fr)), n, n2


def new_source_split(path):
    """train / test2 assignment of a new-source real clip: MD5 of its path, even -> train (deterministic, about 50 / 50)."""
    return "train" if int(hashlib.md5(str(path).encode()).hexdigest(), 16) % 2 == 0 else "test2"


def append_rows():
    df = pd.read_csv(MAN)
    isnew = df.source_dataset.isin(["pexels", "hmdb51", "ssv2"]).values
    if isnew.any(): return df, int(np.argmax(isnew))           # already appended (resume)
    shutil.copy(MAN, MAN.with_name("synthetic_genvideo_only.csv"))
    sc = pd.read_csv("runs/real2_scores.csv")
    new = pd.DataFrame({"video_id": "r2/" + sc.source + "/" + sc.path.str.split("/").str[-1], "path": sc.path, "origin": "real", "label": 0,
                        "generator": "real", "source_dataset": sc.source,
                        "split": [new_source_split(p) for p in sc.path]})
    n0 = len(df); df = pd.concat([df, new], ignore_index=True); df.to_csv(MAN, index=False)
    print(new.groupby(["source_dataset", "split"]).size()); return df, n0


def main():
    df, n0 = append_rows(); rows = np.arange(n0, len(df))
    assert n0 == 14748, n0
    import open_clip
    m, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai"); m = m.half().cuda().eval()
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda").view(1, 3, 1, 1)
    grab = {}
    for L in LAYERS: m.visual.transformer.resblocks[L].register_forward_hook(lambda mod, i, o, L=L: grab.__setitem__(L, o))

    def embed(fr):
        b = fr.shape[0]; x = fr.cuda().flatten(0, 1).permute(0, 3, 1, 2).float() / 255
        x = torch.nn.functional.interpolate(x, size=224, mode="bicubic", antialias=True, align_corners=False)
        with torch.no_grad(): e = m.encode_image(((x - mean) / std).half())
        ml = torch.cat([(grab[L][:, 0] if grab[L].shape[0] == x.shape[0] else grab[L][0]).float() for L in LAYERS], -1)
        return e.view(b, 16, -1).cpu().numpy().astype(np.float16), ml.view(b, 16, -1).cpu().numpy().astype(np.float16)

    F = Path("data/features")
    for c0 in range(0, len(rows), CHUNK):
        k = n0 // CHUNK + 1 + c0 // CHUNK; name = f"chunk_{k:04d}.npz"; ri = rows[c0:c0 + CHUNK]
        if (F / "v2" / "w2" / name).exists(): continue
        E, T, Q, N, ML, E2, N2 = [], [], [], [], [], [], []
        for fr, fr2, t, q, n, n2 in tqdm(DataLoader(DS(df.path.values[ri].tolist()), batch_size=8, num_workers=8), desc=name):
            e, ml = embed(fr); e2, _ = embed(fr2)
            E.append(e); ML.append(ml); E2.append(e2); T.append(t.numpy()); Q.append(q.numpy()); N.append(n.numpy()); N2.append(n2.numpy())
        E, ML, E2, N, N2 = map(np.concatenate, (E, ML, E2, N, N2)); z = np.zeros((len(ri), 16, 768), np.float16)
        np.savez(F / "ViT-L-14" / name, video_id=df.video_id.values[ri], emb=E, temporal=np.concatenate(T), freq=np.concatenate(Q), n_frames=N)
        np.savez(F / "v2" / "ml" / name, row_idx=ri, ml=ML)
        np.savez(F / "v2" / "w0" / name, row_idx=ri, valid=N >= 1, clip=np.zeros(0), dino=z)
        np.savez(F / "v2" / "w2" / name, row_idx=ri, valid=N2 >= 12, clip=np.where((N2 >= 12)[:, None, None], E2, 0).astype(np.float16), dino=z)


if __name__ == "__main__":
    main()
