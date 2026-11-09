"""The trained forensic tools, the fusion models (one per tool subset) and window feature extraction.

Features for one analysis window: emb (16, 768) L2-normalised CLIP frame embeddings, temporal (10), freq (49).
"""
import itertools, time
from pathlib import Path

import joblib
import numpy as np

from deepfake.ingest.normalize import load_frames
from deepfake.tools import clip as clipmod
from deepfake.tools.base import Evidence, ToolResult
from deepfake.tools.handcrafted import frequency_stats, temporal_stats
from deepfake.tools.temporal_head import Head

import torch

BASE = ("clip_univfd", "synth_video")
OPTIONAL = ("temporal_head", "temporal", "frequency")
ALL_TOOLS = BASE + OPTIONAL
COST = {"clip_univfd": 1, "synth_video": 1, "temporal_head": 1, "temporal": 3, "frequency": 1}   # relative cost units
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))


def tool_input(name, f):
    e = f["emb"]; sim = (e[1:] * e[:-1]).sum(-1)
    if name == "clip_univfd": return e.mean(0)[None]
    if name == "synth_video": return np.concatenate([e.mean(0), e.std(0), [sim.mean(), sim.std(), sim.min()]])[None]
    if name == "temporal": return f["temporal"][None]
    if name == "frequency": return f["freq"][None]
    raise KeyError(name)


def window_features(path, start=0.0):
    fr, n = load_frames(path, start)
    if n == 0:
        return None
    return dict(emb=clipmod.embed(fr), temporal=temporal_stats(fr) if n >= 2 else np.zeros(10, np.float32),
                freq=frequency_stats(fr), n_frames=n, start=start, frames=fr)


def fusion_key(tools, cm=False):
    return "+".join(sorted(tools)) + ("|cm" if cm else "")


class Suite:
    BASE, OPTIONAL, ALL, COST = BASE, OPTIONAL, ALL_TOOLS, COST
    window_features = staticmethod(window_features)

    def __init__(self, path="models/system.joblib", device="cuda"):
        d = joblib.load(path); self.models = d["models"]; self.fusion = d["fusion"]; self.meta = d["meta"]
        self.cm = d.get("case_memory"); self.device = device
        self.head = Head().to(device); self.head.load_state_dict(d["head_state"]); self.head.eval()

    def score(self, name, f):
        if name == "temporal_head":
            with torch.no_grad():
                return float(torch.sigmoid(self.head(torch.from_numpy(f["emb"][None]).to(self.device))).item())
        return float(self.models[name].predict_proba(tool_input(name, f))[:, 1][0])

    def run_tool(self, name, f, run_id, window=0):
        t0 = time.time(); s = self.score(name, f)
        ev = [Evidence("value", f"{name} P(synthetic)={s:.3f}", f["start"], f["start"] + 2.0)]
        if name == "clip_univfd":                       # per-frame suspicion timeline (replaces Grad-CAM: frozen backbone)
            pf = self.models[name].predict_proba(f["emb"])[:, 1]
            for i in np.argsort(-pf)[:3]:
                ev.append(Evidence("frame_range", f"frame {int(i)} P(synthetic)={pf[i]:.3f}", f["start"] + i / 8, f["start"] + (i + 1) / 8))
        return ToolResult(f"{name}#{run_id}", name, self.meta["version"], s, abs(s - 0.5) * 2, ev,
                          {"window_start_s": f["start"], "frames": 16}, time.time() - t0)

    def case_similarity(self, f):
        if self.cm is None: return 0.0
        v = f["emb"].mean(0); v /= np.linalg.norm(v) + 1e-8
        return float((self.cm @ v).max())

    def fuse(self, scores: dict, cm_sim: float | None = None):
        """scores: tool -> list of window scores; windows are averaged in logit space, then fused."""
        tools = tuple(t for t in ALL_TOOLS if t in scores)
        x = [float(np.mean(logit(np.array(scores[t])))) for t in sorted(tools)]
        key = fusion_key(tools, cm_sim is not None)
        if cm_sim is not None: x.append(cm_sim)
        return float(self.fusion[key].predict_proba(np.array([x]))[0, 1])
