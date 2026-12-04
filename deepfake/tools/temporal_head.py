"""Small learned spatio-temporal head over per-frame CLIP embeddings (DeMamba-style role, 6 GB friendly)."""
import numpy as np
import torch
from torch import nn


class Head(nn.Module):
    def __init__(self, d_in=768, d=128):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(0.3), nn.Linear(d_in, d), nn.GELU())
        self.pos = nn.Parameter(torch.zeros(1, 16, d))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.2, batch_first=True, norm_first=True), 1)
        self.out = nn.Linear(2 * d, 1)

    def forward(self, x):
        h = self.enc(self.proj(x) + self.pos)
        return self.out(torch.cat([h.mean(1), h.max(1).values], 1)).squeeze(1)


def fit_predict(E, y, tr_idx, pred_idx, epochs=20, seed=0, dev="cuda", return_model=False):
    torch.manual_seed(seed)
    m = Head(E.shape[-1]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * ((len(tr_idx) + 127) // 128))
    pw = torch.tensor((y[tr_idx] == 0).sum() / max((y[tr_idx] == 1).sum(), 1), device=dev, dtype=torch.float32)
    Xt = torch.from_numpy(E[tr_idx]).to(dev); yt = torch.from_numpy(y[tr_idx]).float().to(dev)
    for _ in range(epochs):
        m.train(); perm = torch.randperm(len(tr_idx), device=dev)
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]; x = Xt[b]
            x = x * (torch.rand(x.shape[0], 16, 1, device=dev) > 0.1)          # frame dropout
            loss = nn.functional.binary_cross_entropy_with_logits(m(x), yt[b], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(pred_idx), 512):
            out.append(torch.sigmoid(m(torch.from_numpy(E[pred_idx[i:i + 512]]).to(dev))).cpu().numpy())
    preds = np.concatenate(out)
    return (preds, m) if return_model else preds


def train(Xt, yt, seed=0, epochs=20, dev="cuda"):
    """Train a Head on Xt (n,16,D fp16, GPU or pinned CPU; batches are copied to dev) / yt (n,) on dev, return the model."""
    torch.manual_seed(seed)
    m = Head(Xt.shape[-1]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * ((len(Xt) + 127) // 128))
    yf = yt.float(); pw = (yf == 0).sum() / (yf == 1).sum().clamp(min=1)
    for _ in range(epochs):
        m.train(); perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]; x = Xt[b.to(Xt.device)].to(dev).float() * (torch.rand(len(b), 16, 1, device=dev) > 0.1)
            loss = nn.functional.binary_cross_entropy_with_logits(m(x), yf[b], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m.eval()


@torch.no_grad()
def predict(m, X, dev="cuda"):
    """X numpy / tensor (n,16,D) -> probabilities (n,)."""
    X = torch.as_tensor(X)
    return np.concatenate([torch.sigmoid(m(X[i:i + 512].to(dev).float())).cpu().numpy() for i in range(0, len(X), 512)])
