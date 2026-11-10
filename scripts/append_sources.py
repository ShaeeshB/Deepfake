"""Append clips from a source list to the training manifest and extract their features into every feature bank.

Generalises scripts/extract_real2.py. The list (CSV) has columns: path, source_dataset, label (0 real / 1 fake), generator, split.
Rows already in the manifest (same path) are skipped, so the script is resumable. New rows are APPENDED to data/manifest/synthetic.csv
(existing row indices never move) and their features are written to new chunks numbered after the last existing chunk, in every bank:
  data/features/ViT-L-14/chunk_NNNN   video_id, emb, temporal, freq, n_frames   (rows in manifest order: required by Data)
  data/features/v2/ml/chunk_NNNN      row_idx, ml
  data/features/v2/w0/chunk_NNNN      row_idx, valid, clip (empty), dino (zeros)
  data/features/v2/w2|w4/chunk_NNNN   row_idx, valid (>= 12 frames in the window), clip, dino (zeros)   (w4 only if that bank exists)

  python scripts/append_sources.py data/manifest/real3_rows.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from deepfake.ingest.normalize import load_frames
from deepfake.tools.handcrafted import frequency_stats, temporal_stats

LAYERS = [7, 11, 15, 19, 23]; CHUNK = 500; MAN = Path("data/manifest/synthetic.csv"); F = Path("data/features")


class DS(Dataset):
    def __init__(self, paths, w4): self.p, self.w4 = paths, w4
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        fr, n = load_frames(self.p[i], 0.0); fr2, n2 = load_frames(self.p[i], 2.0)
        fr4, n4 = load_frames(self.p[i], 4.0) if self.w4 else (np.zeros_like(fr), 0)
        t = temporal_stats(fr) if n >= 2 else np.zeros(10, np.float32)
        return torch.from_numpy(fr), torch.from_numpy(fr2), torch.from_numpy(fr4), torch.from_numpy(t), torch.from_numpy(frequency_stats(fr)), n, n2, n4


def append(rows):
    df = pd.read_csv(MAN); have = set(df.path)
    new = rows[~rows.path.isin(have)].copy()
    if len(new):
        new["video_id"] = new.source_dataset + "/" + new.path.str.split("/").str[-1]
        new["origin"] = np.where(new.label == 1, "fake", "real")
        df = pd.concat([df, new], ignore_index=True)[df.columns]; df.to_csv(MAN, index=False)
    return df


def main(listing):
    rows = pd.read_csv(listing); df = append(rows)
    done = sum(len(np.load(f, allow_pickle=True)["video_id"]) for f in sorted((F / "ViT-L-14").glob("chunk_*.npz")))
    todo = np.arange(done, len(df))
    if not len(todo): print("nothing to extract"); return
    assert set(df.path.values[todo]) <= set(rows.path), "unextracted manifest rows that are not in this listing"
    w4 = (F / "v2" / "w4").exists() and any((F / "v2" / "w4").glob("chunk_*.npz"))
    first = 1 + max(int(f.stem.split("_")[1]) for b in ("ViT-L-14", "v2/ml", "v2/w0", "v2/w2", "v2/w4") for f in (F / b).glob("chunk_*.npz"))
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
        ml = torch.cat([grab[L][:, 0].float() for L in LAYERS], -1)
        return e.view(b, 16, -1).cpu().numpy().astype(np.float16), ml.view(b, 16, -1).cpu().numpy().astype(np.float16)

    for c0 in range(0, len(todo), CHUNK):
        name = f"chunk_{first + c0 // CHUNK:04d}.npz"; ri = todo[c0:c0 + CHUNK]
        E, T, Q, N, ML, E2, N2, E4, N4 = [], [], [], [], [], [], [], [], []
        for fr, fr2, fr4, t, q, n, n2, n4 in tqdm(DataLoader(DS(df.path.values[ri].tolist(), w4), batch_size=8, num_workers=8), desc=name):
            e, ml = embed(fr); e2, _ = embed(fr2); E.append(e); ML.append(ml); E2.append(e2)
            E4.append(embed(fr4)[0] if w4 else np.zeros_like(e)); T.append(t.numpy()); Q.append(q.numpy()); N.append(n.numpy()); N2.append(n2.numpy()); N4.append(n4.numpy())
        E, ML, E2, E4, N, N2, N4 = map(np.concatenate, (E, ML, E2, E4, N, N2, N4)); z = np.zeros((len(ri), 16, 768), np.float16)
        np.savez(F / "ViT-L-14" / name, video_id=df.video_id.values[ri], emb=E, temporal=np.concatenate(T), freq=np.concatenate(Q), n_frames=N)
        np.savez(F / "v2" / "ml" / name, row_idx=ri, ml=ML)
        np.savez(F / "v2" / "w0" / name, row_idx=ri, valid=N >= 1, clip=np.zeros(0), dino=z)
        np.savez(F / "v2" / "w2" / name, row_idx=ri, valid=N2 >= 12, clip=np.where((N2 >= 12)[:, None, None], E2, 0).astype(np.float16), dino=z)
        if w4: np.savez(F / "v2" / "w4" / name, row_idx=ri, valid=N4 >= 12, clip=np.where((N4 >= 12)[:, None, None], E4, 0).astype(np.float16), dino=z)
        print("wrote", name, len(ri), "rows", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
