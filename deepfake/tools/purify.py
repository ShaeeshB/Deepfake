"""Randomised input purification (optional defence against small adversarial perturbations, README 6.12).

Each copy of the 16 normalised frames is down-scaled by a random factor and scaled back (destroys high-frequency perturbation
structure), JPEG re-encoded at a random quality, and given light Gaussian noise. Tool scores are averaged in logit space over K
random copies. The parameters of a copy are drawn per call, so an attacker cannot pre-compute the exact transform; an adaptive
attacker can still optimise through the distribution of transforms (expectation over transformation), which scripts/adversarial_defense.py
measures. The torch version is differentiable except for JPEG, which uses a straight-through (identity) gradient.
"""
import cv2
import numpy as np
import torch

SCALE = (0.5, 0.8); JPEG_Q = (40, 70); NOISE = 3 / 255


def params(rng):
    return dict(scale=float(rng.uniform(*SCALE)), q=int(rng.integers(JPEG_Q[0], JPEG_Q[1] + 1)), seed=int(rng.integers(2 ** 31)))


def purify_frames(fr, p):
    """fr: (T, H, W, 3) uint8 RGB -> purified copy, same shape and dtype."""
    T, H, W, _ = fr.shape; h, w = max(8, int(H * p["scale"])), max(8, int(W * p["scale"]))
    noise = np.random.default_rng(p["seed"]).normal(0, NOISE * 255, fr.shape)
    out = np.empty_like(fr)
    for i, f in enumerate(fr):
        g = cv2.resize(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_LINEAR)
        ok, buf = cv2.imencode(".jpg", g[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, p["q"]])
        g = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].astype(np.float64) + noise[i]
        out[i] = np.clip(np.round(g), 0, 255).astype(np.uint8)
    return out


def purify_torch(x, p):
    """x: (T, 3, H, W) float in [0, 1] -> purified copy; JPEG is applied in the forward pass with an identity gradient (BPDA)."""
    T, _, H, W = x.shape; h, w = max(8, int(H * p["scale"])), max(8, int(W * p["scale"]))
    z = torch.nn.functional.interpolate(x, size=(h, w), mode="area")
    z = torch.nn.functional.interpolate(z, size=(H, W), mode="bilinear", align_corners=False)
    with torch.no_grad():
        u8 = (z.permute(0, 2, 3, 1).clamp(0, 1) * 255).round().byte().cpu().numpy()
        j = []
        for f in u8:
            ok, buf = cv2.imencode(".jpg", f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, p["q"]]); j.append(cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1])
        jz = torch.from_numpy(np.stack(j)).to(x.device).permute(0, 3, 1, 2).float() / 255
    z = z + (jz - z).detach()                                                    # straight-through JPEG
    g = torch.Generator(device="cpu").manual_seed(p["seed"])
    return (z + torch.randn(z.shape, generator=g).to(x.device) * NOISE).clamp(0, 1)
