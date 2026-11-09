"""Multi-layer CLIP features: CLS tokens from intermediate ViT-L/14 blocks (low-level artifacts survive in mid layers).
Stores (N, 16, 5*1024) fp16 for the first window, chunked and resumable."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from deepfake.ingest.normalize import load_frames

LAYERS = [7, 11, 15, 19, 23]


class DS(Dataset):
    def __init__(self, paths): self.p = paths
    def __len__(self): return len(self.p)
    def __getitem__(self, i): fr, n = load_frames(self.p[i]); return torch.from_numpy(fr), n


def main():
    import open_clip
    m, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai"); m = m.half().cuda().eval()
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda").view(1, 3, 1, 1)
    grabbed = {}
    for L in LAYERS:
        m.visual.transformer.resblocks[L].register_forward_hook(lambda mod, i, o, L=L: grabbed.__setitem__(L, o))
    df = pd.read_csv("data/manifest/synthetic.csv"); out = Path("data/features/v2/ml"); out.mkdir(parents=True, exist_ok=True)
    for c0 in range(0, len(df), 500):
        f = out / f"chunk_{c0 // 500:04d}.npz"
        if f.exists(): continue
        sub = df.iloc[c0:c0 + 500]; R = []
        for fr, n in tqdm(DataLoader(DS(sub.path.tolist()), batch_size=8, num_workers=6), desc=f.name):
            b = fr.shape[0]; x = fr.cuda().flatten(0, 1).permute(0, 3, 1, 2).float() / 255
            x = torch.nn.functional.interpolate(x, size=224, mode="bicubic", antialias=True, align_corners=False)
            with torch.no_grad(): m.encode_image(((x - mean) / std).half())
            cls = []
            for L in LAYERS:
                o = grabbed[L]; o = o[:, 0] if o.shape[0] == x.shape[0] else o[0]      # (B, seq, W) batch-first, else (seq, B, W)
                cls.append(o.float())
            R.append(torch.cat(cls, -1).view(b, 16, -1).cpu().numpy().astype(np.float16))
        np.savez(f, row_idx=sub.index.values, ml=np.concatenate(R))


if __name__ == "__main__":
    main()
