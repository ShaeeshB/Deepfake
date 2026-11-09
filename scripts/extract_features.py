"""Extract per-video features for every clip in data/manifest/synthetic.csv (resumable, chunked).

Per video: CLIP per-frame embeddings (16 x D, fp16), temporal stats, frequency stats.
    python scripts/extract_features.py --model ViT-L-14
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from deepfake.ingest.normalize import load_frames
from deepfake.tools.handcrafted import frequency_stats, temporal_stats


class DS(Dataset):
    def __init__(self, paths): self.paths = paths
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        fr, n = load_frames(self.paths[i])
        t = temporal_stats(fr) if n >= 2 else np.zeros(10, np.float32)
        return torch.from_numpy(fr), torch.from_numpy(t), torch.from_numpy(frequency_stats(fr)), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ViT-L-14"); ap.add_argument("--pretrained", default="openai")
    ap.add_argument("--chunk", type=int, default=500); ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms(a.model, pretrained=a.pretrained)
    model = model.half().cuda().eval()
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda").view(1, 3, 1, 1)
    df = pd.read_csv("data/manifest/synthetic.csv")
    out = Path("data/features") / a.model; out.mkdir(parents=True, exist_ok=True)
    for c0 in range(0, len(df), a.chunk):
        f = out / f"chunk_{c0 // a.chunk:04d}.npz"
        if f.exists(): continue
        sub = df.iloc[c0:c0 + a.chunk]
        dl = DataLoader(DS(sub.path.tolist()), batch_size=8, num_workers=a.workers)
        E, T, F, N = [], [], [], []
        for fr, t, fq, n in tqdm(dl, desc=f.name):
            b = fr.shape[0]
            x = fr.cuda().flatten(0, 1).permute(0, 3, 1, 2).float() / 255
            x = torch.nn.functional.interpolate(x, size=224, mode="bicubic", antialias=True, align_corners=False)
            with torch.no_grad():
                e = model.encode_image(((x - mean) / std).half())
            E.append(e.view(b, 16, -1).cpu().numpy().astype(np.float16)); T.append(t.numpy()); F.append(fq.numpy()); N.append(n.numpy())
        np.savez(f, video_id=sub.video_id.values, emb=np.concatenate(E), temporal=np.concatenate(T),
                 freq=np.concatenate(F), n_frames=np.concatenate(N))

if __name__ == "__main__":
    main()
