"""Adversarial robustness (README §6.12): white-box PGD against the deployed detector.

Threat model. The attacker knows the deployed model and perturbs the 16 normalised frames of the first window (256 x 256, the
pipeline's own input) within an L-inf ball of radius eps, to push generated clips below the threshold (evasion). The objective is
the differentiable part of the fused logit: the fusion's weights times the logits of clip_univfd, ml_univfd, temporal_head and
ml_head (through the frozen CLIP ViT-L/14). The other three tools (LightGBM, flow, spectrum) are not differentiable; the attacked
frames are still scored by all seven tools and the full fusion, so their contribution is a transfer effect.

Two evaluation points per clip and eps:
  input   the attacked frames go straight into the tools (the strongest case: the attacker controls the model input)
  file    the attacked frames are written as an H.264 video (CRF 18) and re-read through the normal pipeline
          (decode, crop, resize, JPEG round trip), i.e. what survives if the attack is delivered as a file.
Only the first window is used (single-window agent), so these numbers are for the 2 s that are attacked.
This is not an adaptive attack through the codec / JPEG; a stronger attacker (expectation over transformations) could do better.

  python scripts/adversarial.py [N_PER_GEN=10] [TAG]   -> runs/adversarial[TAG].json   (2 x N real clips are attacked the other way)
  (DEEPFAKE_MODEL=path attacks and scores another model: the attack is always white-box against the model being scored)
"""
import json, subprocess, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch

from deepfake.ingest.normalize import load_frames
from deepfake.tools import clip as clipmod
from deepfake.tools.handcrafted import frequency_stats, temporal_stats
from deepfake.tools.suite2 import Suite2, fusion_key
from deepfake.tools.system2 import ALL

import os
DEV = "cuda"; EPS = [0.0, 2 / 255, 4 / 255, 8 / 255]; STEPS = 10; CHUNK = int(os.environ.get("ADV_CHUNK", "8")); DIFF = ("clip_univfd", "ml_univfd", "temporal_head", "ml_head")


def torch_linear(pipe):
    sc, lr = pipe.steps[0][1], pipe.steps[-1][1]
    mu, sd = torch.tensor(sc.mean_, device=DEV, dtype=torch.float32), torch.tensor(sc.scale_, device=DEV, dtype=torch.float32)
    w, b = torch.tensor(lr.coef_[0], device=DEV, dtype=torch.float32), float(lr.intercept_[0])
    return lambda x: (((x - mu) / sd) * w).sum(-1) + b


class Surrogate:
    """Frames (16,3,256,256) in [0,1] -> differentiable part of the fused logit (and the per-tool logits)."""
    def __init__(self, suite):
        clipmod.embed(np.zeros((1, 256, 256, 3), np.uint8)); self.m = clipmod._state["m"]
        for p in self.m.parameters(): p.requires_grad_(False)
        self.grab = {}
        for L in clipmod.ML_LAYERS: self.m.visual.transformer.resblocks[L].register_forward_hook(lambda mod, i, o, L=L: self.grab.__setitem__(L, o))
        self.mean, self.std = clipmod._state["mean"], clipmod._state["std"]
        self.lin = {t: torch_linear(suite.tools[t][2]) for t in ("clip_univfd", "ml_univfd")}; self.heads = suite.heads
        for h in self.heads.values():
            for p in h.parameters(): p.requires_grad_(False)
        fus = suite.fusion[fusion_key(tuple(t for t in ALL), False)]; order = sorted(ALL)
        self.w = {t: float(fus.coef_[0][order.index(t)]) for t in DIFF}

    def feats(self, x):
        z = torch.nn.functional.interpolate(x, size=224, mode="bicubic", antialias=True, align_corners=False)
        with torch.autocast("cuda", dtype=torch.float16):
            e = self.m.encode_image(((z - self.mean) / self.std).half()).float()
        e = e / (e.norm(dim=-1, keepdim=True) + 1e-8)
        ml = torch.stack([self.grab[L][:, 0].float() for L in clipmod.ML_LAYERS], 1); ml = (ml / (ml.norm(dim=-1, keepdim=True) + 1e-8)).flatten(1)
        return e, ml

    def objective(self, e, ml):
        lg = {"clip_univfd": self.lin["clip_univfd"](e.mean(0)), "ml_univfd": self.lin["ml_univfd"](ml.mean(0)),
              "temporal_head": self.heads["temporal_head"](e[None])[0], "ml_head": self.heads["ml_head"](ml[None])[0]}
        return sum(self.w[t] * lg[t] for t in DIFF), lg

    def grad(self, x, direction, chunk=None):
        """Exact d(direction * objective)/dx, backpropagated through CLIP a few frames at a time (fits next to other GPU jobs)."""
        with torch.no_grad(): e, ml = self.feats(x)
        e, ml = e.detach().requires_grad_(True), ml.detach().requires_grad_(True)
        chunk = chunk or CHUNK; obj, _ = self.objective(e, ml); ge, gml = torch.autograd.grad(direction * obj, [e, ml]); g = torch.zeros_like(x)
        for i in range(0, len(x), chunk):
            xc = x[i:i + chunk].detach().requires_grad_(True); ec, mc = self.feats(xc)
            torch.autograd.backward([ec, mc], [ge[i:i + chunk], gml[i:i + chunk]]); g[i:i + chunk] = xc.grad
        return g, float(obj)


def pgd(sur, fr, eps, direction):
    """direction -1: push towards 'real' (evasion of a fake); +1: push towards 'fake'."""
    x0 = torch.from_numpy(fr).to(DEV).permute(0, 3, 1, 2).float() / 255
    if eps == 0: return fr
    x = (x0 + torch.empty_like(x0).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(STEPS):
        g, _ = sur.grad(x, direction)
        x = (x + (eps / 4) * g.sign()).clamp(x0 - eps, x0 + eps).clamp(0, 1)
    return (x.permute(0, 2, 3, 1) * 255).round().clamp(0, 255).byte().cpu().numpy()


def fused(suite, fr):
    clip_e, ml_e = clipmod.embed_clip_ml(fr)
    f = dict(emb=dict(clip=clip_e, ml=ml_e), n_frames=16, start=0.0, temporal=temporal_stats(fr), freq=frequency_stats(fr))
    scores = {t: [suite.score(t, f)] for t in ALL}
    return suite.fuse(scores), {t: s[0] for t, s in scores.items()}


def via_file(fr, td):
    """Write the frames as an 8 fps H.264 file (CRF 18) and read it back through the normal pipeline."""
    src, dst = Path(td) / "f_%02d.png", Path(td) / "adv.mp4"
    import cv2
    for i, im in enumerate(fr): cv2.imwrite(str(src).replace("%02d", f"{i:02d}"), im[:, :, ::-1])
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "8", "-i", str(src), "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(dst)], check=True)
    out, n = load_frames(str(dst), 0.0); return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10; TAG = sys.argv[2] if len(sys.argv) > 2 else ""
    df = pd.read_csv("data/manifest/synthetic.csv"); rng = np.random.default_rng(5)
    fakes = np.concatenate([rng.choice(np.where(df.generator.values == g)[0], n, replace=False) for g in ("Sora2", "Veo3", "Latte", "Wan2")])
    reals = rng.choice(np.where((df.label.values == 0) & (df.split.values == "test"))[0], 2 * n, replace=False)
    suite = Suite2(); sur = Surrogate(suite); rows = []
    with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
        for kind, idx, direction in (("fake", fakes, -1), ("real", reals, +1)):
            for k, i in enumerate(idx):
                fr, nf = load_frames(df.path.iloc[i], 0.0)
                for eps in EPS:
                    adv = pgd(sur, fr, eps, direction)
                    p_in, tools = fused(suite, adv); p_file, _ = fused(suite, via_file(adv, td))
                    linf = float(np.abs(adv.astype(int) - fr.astype(int)).max()) / 255
                    rows.append(dict(kind=kind, idx=int(i), generator=df.generator.iloc[i], eps=eps, linf=linf, p_input=p_in, p_file=p_file, **{f"t_{t}": v for t, v in tools.items()}))
                print(kind, k, df.generator.iloc[i], " ".join(f"{r['eps'] * 255:.0f}:{r['p_input']:.2f}/{r['p_file']:.2f}" for r in rows[-len(EPS):]), flush=True)
    R = pd.DataFrame(rows); R.to_csv(f"runs/adversarial_scores{TAG}.csv", index=False)
    out = {}
    for (kind, eps), g in R.groupby(["kind", "eps"]):
        key = f"{kind}_eps{round(eps * 255)}"
        flag = lambda c: float((g[c] >= 0.5).mean())
        out[key] = {"n": len(g), "flagged_fake_input": flag("p_input"), "flagged_fake_file": flag("p_file"), "median_p_input": float(g.p_input.median()),
                    "median_p_file": float(g.p_file.median()), "flagged_by_tool_input": {t: float((g[f"t_{t}"] >= 0.5).mean()) for t in ALL}}
        if kind == "fake": out[key]["by_generator_input"] = {gg: float((h.p_input >= 0.5).mean()) for gg, h in g.groupby("generator")}
    Path(f"runs/adversarial{TAG}.json").write_text(json.dumps(out, indent=1)); print(json.dumps({k: (v["flagged_fake_input"], v["flagged_fake_file"]) for k, v in out.items()}, indent=1))
