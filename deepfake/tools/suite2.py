"""Inference-time interface for the improved system (two backbones, multi-window). Drop-in for tools.suite.Suite:
the agent calls run_tool / case_similarity / fuse and reads BASE / OPTIONAL / ALL / COST from the suite object."""
import os, time

import joblib
import numpy as np
import torch

from deepfake.ingest.normalize import load_frames
from deepfake.tools import clip as clipmod
from deepfake.tools.base import Evidence, ToolResult
from deepfake.tools.handcrafted import frequency_stats, temporal_stats
from deepfake.tools.system2 import ALL, BASE, OPTIONAL, TOOLS, _feat, logit
from deepfake.tools.temporal_head import Head

COST = {"clip_univfd": 1, "synth_video": 1, "ml_univfd": 1, "temporal_head": 1, "ml_head": 1, "temporal": 3, "frequency": 1}
WINDOWED = {"clip_univfd", "synth_video", "temporal_head"}      # tools trained / scored on later windows too; the rest use the first window only
WINDOW_STARTS = (0.0, 2.0, 4.0)


def fusion_key(tools, cm=False): return "+".join(sorted(tools)) + ("|cm" if cm else "")


def window_features(path, start=0.0, hand=True):
    fr, n = load_frames(path, start)
    if n == 0 or (start > 0 and n < 12): return None
    return frame_features(fr, n, start, hand)


def frame_features(fr, n, start=0.0, hand=True):
    clip_e, ml_e = clipmod.embed_clip_ml(fr)
    f = dict(emb=dict(clip=clip_e, ml=ml_e) if start == 0 else dict(clip=clip_e), n_frames=n, start=start, frames=fr)
    if hand:
        f["temporal"] = temporal_stats(fr) if n >= 2 else np.zeros(10, np.float32); f["freq"] = frequency_stats(fr)
    return f


class Suite2:
    BASE, OPTIONAL, ALL, COST = BASE, OPTIONAL, ALL, COST
    def __init__(self, path=None, device="cuda", purify=0):
        """purify=K > 0: score every window as the logit mean over K randomly purified copies (deepfake.tools.purify), an optional
        defence against small adversarial perturbations that costs K times the compute."""
        self.purify = int(purify)
        d = joblib.load(path or os.environ.get("DEEPFAKE_MODEL", "models/system2.joblib")); self.tools, self.fusion, self.meta, self.cm, self.device = d["tools"], d["fusion"], d["meta"], d["case_memory"], device
        self.heads = {}
        for name, (b, kind, obj) in self.tools.items():
            if kind == "head":
                h = Head(obj["proj.0.weight"].shape[0]).to(device); h.load_state_dict(obj); self.heads[name] = h.eval()

    def supports(self, name, f):
        """Tools beyond the first window must be ones that were trained on later windows; others need first-window features."""
        return name in WINDOWED or f["start"] == 0 and (TOOLS[name][0] == "hand" or TOOLS[name][0] in f["emb"])

    def window_features(self, path, start=0.0):
        f = window_features(path, start)
        if f is None or not self.purify: return f
        from deepfake.tools.purify import params, purify_frames
        rng = np.random.default_rng()                     # fresh, unpredictable transforms on every call
        f["variants"] = [frame_features(purify_frames(f["frames"], params(rng)), f["n_frames"], start) for _ in range(self.purify)]
        return f

    def score(self, name, f):
        if f.get("variants"):
            return float(1 / (1 + np.exp(-np.mean([logit(np.array(self.score(name, v))) for v in f["variants"]]))))
        b, kind = TOOLS[name]
        if b == "hand":
            x = f["temporal"] if kind == "temporal" else f["freq"]
            return float(self.tools[name][2].predict_proba(x[None])[:, 1][0])
        X = f["emb"][b]
        if kind == "head":
            with torch.no_grad(): return float(torch.sigmoid(self.heads[name](torch.from_numpy(X[None]).to(self.device))).item())
        return float(self.tools[name][2].predict_proba(_feat(kind, X[None]))[:, 1][0])

    def run_tool(self, name, f, run_id, window=0):
        t0 = time.time(); s = self.score(name, f)
        ev = [Evidence("value", f"{name} P(synthetic)={s:.3f}", f["start"], f["start"] + 2.0)]
        if name == "clip_univfd":                       # per-frame suspicion timeline (replaces Grad-CAM: frozen backbone)
            m = self.tools[name][2]; pf = m.predict_proba(f["emb"]["clip"])[:, 1]
            for i in np.argsort(-pf)[:3]:
                ev.append(Evidence("frame_range", f"frame {int(i)} P(synthetic)={pf[i]:.3f}", f["start"] + i / 8, f["start"] + (i + 1) / 8))
        return ToolResult(f"{name}#{run_id}", name, self.meta["version"], s, abs(s - 0.5) * 2, ev, {"window_start_s": f["start"], "frames": 16}, time.time() - t0)

    def case_similarity(self, f):
        v = f["emb"]["clip"].mean(0); v = v / (np.linalg.norm(v) + 1e-8)
        return float((self.cm @ v).max())

    def fuse(self, scores, cm_sim=None):
        keep = self.meta.get("deploy_tools") or ALL          # fusion tool subset chosen by nested CV at training time (if recorded)
        tools = tuple(t for t in ALL if t in scores and t in keep)
        x = [float(np.mean(logit(np.array(scores[t])))) for t in sorted(tools)]
        if cm_sim is not None: x.append(cm_sim)
        return float(self.fusion[fusion_key(tools, cm_sim is not None)].predict_proba(np.array([x]))[0, 1])

    def scan(self, path, step=2.0, max_windows=30):
        """Whole-video scan: every `step` seconds, a 2 s window gets the full feature set and all seven tools, and the deployed fusion
        turns it into a per-window probability. Returns [{start, end, p}], in order, up to max_windows windows (60 s by default).
        This localises suspicious segments anywhere in the video; the calibrated verdict itself still comes from the standard
        first-window(s) analysis, because the tools were trained and the fusion calibrated on clip starts."""
        out = []
        for k in range(max_windows):
            start = k * step; fr, n = load_frames(path, start)
            if n == 0 or (k > 0 and n < 12): break
            clip_e, ml_e = clipmod.embed_clip_ml(fr)
            f = dict(emb=dict(clip=clip_e, ml=ml_e), n_frames=n, start=start, frames=fr,
                     temporal=temporal_stats(fr) if n >= 2 else np.zeros(10, np.float32), freq=frequency_stats(fr))
            p = self.fuse({t: [self.score(t, f)] for t in ALL})
            out.append(dict(start=round(start, 2), end=round(start + n / 8, 2), p=round(p, 4)))
        return out
