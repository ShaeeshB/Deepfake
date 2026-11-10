"""Second-generation feature extraction (resumable, chunked): more windows, a DINOv2 backbone, recompression augmentation.

variants
  w0   : DINOv2 embeddings of the existing first window (CLIP already in data/features/ViT-L-14)
  w2   : CLIP + DINOv2 embeddings of the window starting at 2 s (valid only if the clip has >= 12 frames there)
  w4   : same, window at 4 s (python scripts/extract_features2.py --variant w4 --no-dino)
  aug  : CLIP + DINOv2 of the first window after a random recompression / resize / crop (training rows only)
Each chunk stores the manifest row index, a validity mask, and 16 x D frame embeddings per backbone (fp16).
"""
import argparse, hashlib, subprocess, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from deepfake.ingest.normalize import load_frames

PERTS = [["-c:v", "libx264", "-crf", "28"], ["-c:v", "libx264", "-crf", "35"],
         ["-vf", "scale=trunc(iw/4)*2:trunc(ih/4)*2", "-c:v", "libx264", "-crf", "23"],
         ["-vf", "crop=trunc(iw*0.4)*2:trunc(ih*0.4)*2", "-c:v", "libx264", "-crf", "23"],
         ["-vf", "scale=trunc(iw*0.375)*2:trunc(ih*0.375)*2", "-c:v", "libx264", "-crf", "30"]]


class DS(Dataset):
    def __init__(self, paths, ids, start, aug): self.paths, self.ids, self.start, self.aug = paths, ids, start, aug
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        path = self.paths[i]
        if self.aug:
            h = int(hashlib.md5(self.ids[i].encode()).hexdigest(), 16)
            with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
                dst = Path(td) / "v.mp4"
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-t", "2.6", "-i", path, "-an", *PERTS[h % len(PERTS)], "-preset", "veryfast",
                                "-pix_fmt", "yuv420p", str(dst)], capture_output=True)
                fr, n = load_frames(str(dst), 0.0) if dst.exists() else (np.zeros((16, 256, 256, 3), np.uint8), 0)
        else:
            fr, n = load_frames(path, self.start)
        return torch.from_numpy(fr), n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", required=True, choices=["w0", "w2", "w4", "aug"])
    ap.add_argument("--chunk", type=int, default=500); ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--no-dino", action="store_true", help="skip DINOv2 (unused by the deployed system); stores zeros")
    a = ap.parse_args()
    import open_clip, timm
    dev = "cuda"
    use_clip = a.variant != "w0"
    if use_clip:
        clip, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai"); clip = clip.half().to(dev).eval()
    dino = None if a.no_dino else timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).half().to(dev).eval()
    cm = (torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1), torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1))
    im = (torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1))
    df = pd.read_csv("data/manifest/synthetic.csv")
    rows = np.where(((df.label == 1) & (df.split != "test")) | ((df.label == 0) & (df.split == "train")))[0] if a.variant == "aug" else np.arange(len(df))
    start = {"w0": 0.0, "w2": 2.0, "w4": 4.0, "aug": 0.0}[a.variant]
    out = Path("data/features/v2") / a.variant; out.mkdir(parents=True, exist_ok=True)
    for c0 in range(0, len(rows), a.chunk):
        f = out / f"chunk_{c0 // a.chunk:04d}.npz"
        if f.exists(): continue
        ri = rows[c0:c0 + a.chunk]
        dl = DataLoader(DS(df.path.values[ri].tolist(), df.video_id.values[ri].tolist(), start, a.variant == "aug"), batch_size=8, num_workers=a.workers)
        C, D, V = [], [], []
        for fr, n in tqdm(dl, desc=f"{a.variant}/{f.name}"):
            b = fr.shape[0]; ok = (n >= 12) if a.variant != "w0" else (n >= 1)
            c = np.zeros((b, 16, 768), np.float16); d = np.zeros((b, 16, 768), np.float16)
            if ok.any():
                x = fr[ok].to(dev).flatten(0, 1).permute(0, 3, 1, 2).float() / 255
                x = torch.nn.functional.interpolate(x, size=224, mode="bicubic", antialias=True, align_corners=False)
                with torch.no_grad():
                    if dino is not None: d[ok.numpy()] = dino(((x - im[0]) / im[1]).half()).float().cpu().numpy().reshape(-1, 16, 768).astype(np.float16)
                    if use_clip: c[ok.numpy()] = clip.encode_image(((x - cm[0]) / cm[1]).half()).float().cpu().numpy().reshape(-1, 16, 768).astype(np.float16)
            C.append(c); D.append(d); V.append(ok.numpy())
        np.savez(f, row_idx=ri, valid=np.concatenate(V), clip=np.concatenate(C) if use_clip else np.zeros(0), dino=np.concatenate(D))

if __name__ == "__main__":
    main()
