"""Stronger backbone (README §6.14): partial fine-tuning of CLIP ViT-L/14 versus the frozen-feature tools.

The first 20 transformer blocks stay frozen and run without gradients (no stored activations), so the last 4 blocks, the final
LayerNorm and projection, and a linear classifier can be trained on a 6 GB GPU. Training data = the system-split training pool
(Sora 2, Veo 3, Latte and Wan 2 held out; GenVideo and new-source training reals; no augmented copies); classes are balanced by
sampling. 4 random frames of the 16 normalised frames per clip per step; at test time 8 evenly spaced frames, mean logit.
Evaluated on the same held-out set as the system split, the new-source test2 reals and the external fakes, next to the frozen
CLIP probe (clip_univfd) trained on the same pool (from runs/system2_scores<TAG>_seed0.npz when available).

  python scripts/finetune_clip.py [EPOCHS=2]   -> runs/finetune_clip.json, runs/finetune_clip_scores.npz
"""
import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Dataset

from deepfake.eval.metrics import summary
from deepfake.ingest.normalize import load_frames

DEV = "cuda"; HELD = ["Sora2", "Veo3", "Latte", "Wan2"]; FROZEN = 20


class Clips(Dataset):
    def __init__(self, paths, labels, train): self.p, self.y, self.train = paths, labels, train
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        fr, n = load_frames(self.p[i], 0.0); n = max(int(n), 1)
        idx = np.sort(np.random.choice(n, 4, replace=n < 4)) if self.train else np.linspace(0, n - 1, 8).round().astype(int)
        return torch.from_numpy(fr[idx]), int(self.y[i])


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        import open_clip
        m, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai"); self.v = m.visual.float()
        for p in self.v.parameters(): p.requires_grad_(False)
        for b in self.v.transformer.resblocks[FROZEN:]:
            for p in b.parameters(): p.requires_grad_(True)
        for p in list(self.v.ln_post.parameters()) + [self.v.proj]: p.requires_grad_(True)
        self.head = torch.nn.Linear(768, 1)
        self.register_buffer("mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))

    def forward(self, fr):                                          # fr: (B, F, H, W, 3) uint8 -> (B,) logit (mean over frames)
        b, f = fr.shape[:2]; x = fr.flatten(0, 1).permute(0, 3, 1, 2).float() / 255
        x = torch.nn.functional.interpolate(x, size=224, mode="bicubic", antialias=True, align_corners=False); x = (x - self.mean) / self.std
        v = self.v
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            x = v.conv1(x).flatten(2).transpose(1, 2)
            x = torch.cat([v.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1), x], 1) + v.positional_embedding.to(x.dtype)
            x = v.ln_pre(x)
            for blk in v.transformer.resblocks[:FROZEN]: x = blk(x)
        x = x.detach()
        with torch.autocast("cuda", dtype=torch.float16):
            for blk in v.transformer.resblocks[FROZEN:]: x = blk(x)
            e = v.ln_post(x[:, 0]) @ v.proj
        e = e.float(); e = e / (e.norm(dim=-1, keepdim=True) + 1e-8)
        return self.head(e * 10).view(b, f).mean(1)


def score(model, paths, labels, bs=8):
    model.eval(); out = []
    with torch.no_grad():
        for fr, _ in DataLoader(Clips(paths, labels, False), batch_size=bs, num_workers=8):
            out.append(torch.sigmoid(model(fr.to(DEV))).cpu().numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 2; torch.manual_seed(0); np.random.seed(0)
    df = pd.read_csv("data/manifest/synthetic.csv"); y, gen, sp, src = df.label.values, df.generator.values, df.split.values, df.source_dataset.values
    # identical pools to scripts/system2.py (system split): fakes outside test / ext_test and outside HELD; reals of the train split
    tr = np.where(((y == 1) & ~np.isin(sp, ["test", "ext_test"]) & ~np.isin(gen, HELD)) | ((y == 0) & (sp == "train")))[0]
    held = np.concatenate([np.where(np.isin(gen, HELD))[0], np.where((y == 0) & (sp == "test"))[0]])
    extra = np.concatenate([np.where((y == 0) & (sp == "test2"))[0], np.where((y == 1) & (sp == "ext_test"))[0]])
    w = np.where(y[tr] == 1, 0.5 / (y[tr] == 1).mean(), 0.5 / (y[tr] == 0).mean())
    sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(w), num_samples=len(tr), replacement=True)
    dl = DataLoader(Clips(df.path.values[tr], y[tr], True), batch_size=8, sampler=sampler, num_workers=8, drop_last=True)
    model = Model().to(DEV); params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head")], "lr": 1e-5},
                             {"params": model.head.parameters(), "lr": 1e-3}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-5, 1e-3], total_steps=epochs * len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler(); t0 = time.time()
    print(f"train {len(tr)} clips ({int(y[tr].sum())} fake), held {len(held)}, extra {len(extra)}, trainable params {sum(p.numel() for p in params) / 1e6:.1f}M", flush=True)
    for ep in range(epochs):
        model.train(); tot = 0
        for k, (fr, lab) in enumerate(dl):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(fr.to(DEV)), lab.float().to(DEV))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tot += float(loss)
            if k % 200 == 0: print(f"epoch {ep} step {k}/{len(dl)} loss {tot / (k + 1):.4f} {time.time() - t0:.0f}s", flush=True)
    ph = score(model, df.path.values[held], y[held]); pe = score(model, df.path.values[extra], y[extra])
    np.savez("runs/finetune_clip_scores.npz", held=held, p_held=ph, extra=extra, p_extra=pe)
    res = {"finetuned": summary(y[held], ph), "epochs": epochs, "train_clips": int(len(tr)), "frozen_blocks": FROZEN,
           "finetuned_new_source_fpr": {s: float((pe[(y[extra] == 0) & (src[extra] == s)] >= 0.5).mean()) for s in np.unique(src[extra][y[extra] == 0])},
           "finetuned_ext_tpr": {g: float((pe[(y[extra] == 1) & (gen[extra] == g)] >= 0.5).mean()) for g in np.unique(gen[extra][y[extra] == 1])}}
    ref = next((f for f in sorted(Path("runs").glob("system2_scores*_seed0.npz")) if "lsoo" not in f.name and "noms" not in f.name), None)
    if ref is not None:
        z = np.load(ref)
        if np.array_equal(z["held"], held):
            res["frozen_clip_univfd"] = summary(y[held], z["S_clip_univfd"]); res["frozen_fusion"] = summary(y[held], z["S_fusion_all"]); res["reference"] = ref.name
    Path("runs/finetune_clip.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: (v if not isinstance(v, dict) or "auc" not in v else {q: round(v[q], 3) for q in ("auc", "bal_acc", "tpr", "tnr")}) for k, v in res.items()}, indent=1))
