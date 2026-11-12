"""Tests for the synthetic-video track: normalisation, metrics, knowledge base, guardrail, agent control flow, manifest."""
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deepfake.eval.metrics import bootstrap_ci, ece, eer, summary, tpr_at_fpr
from deepfake.report import generator as G
from deepfake.tools.base import Evidence, ToolResult


# ---------------------------------------------------------------- metrics
def test_perfect_scores():
    y = np.array([0, 0, 0, 1, 1, 1]); p = np.array([0.05, 0.1, 0.2, 0.8, 0.9, 0.95])
    s = summary(y, p)
    assert s["auc"] == 1.0 and s["bal_acc"] == 1.0 and s["tpr"] == 1.0 and s["tnr"] == 1.0
    assert eer(y, p) == 0.0 and tpr_at_fpr(y, p) == 1.0


def test_balanced_accuracy_ignores_class_ratio():
    y = np.array([1] * 90 + [0] * 10); p = np.array([0.9] * 90 + [0.9] * 10)        # predicts "fake" for everything
    s = summary(y, p)
    assert s["acc"] == pytest.approx(0.9) and s["bal_acc"] == pytest.approx(0.5)


def test_ece_zero_when_calibrated_and_large_when_not():
    rng = np.random.default_rng(0); p = rng.uniform(0, 1, 20000); y = (rng.uniform(0, 1, 20000) < p).astype(int)
    assert ece(y, p) < 0.03
    assert ece(np.zeros(100, int), np.full(100, 0.9)) > 0.8


def test_bootstrap_ci_brackets_the_estimate():
    rng = np.random.default_rng(1); y = rng.integers(0, 2, 400); p = np.clip(y * 0.3 + rng.normal(0.35, 0.25, 400), 0, 1)
    lo, hi = bootstrap_ci(y, p)
    from sklearn.metrics import roc_auc_score
    assert lo <= roc_auc_score(y, p) <= hi and hi - lo < 0.15


# ---------------------------------------------------------------- normalisation
def _make_video(path, w, h, fps, secs):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate={fps}:duration={secs}",
                    "-pix_fmt", "yuv420p", str(path)], check=True)


@pytest.mark.parametrize("w,h,fps,secs", [(640, 360, 24, 4), (256, 256, 8, 3), (1280, 720, 30, 4)])
def test_load_frames_is_format_independent(tmp_path, w, h, fps, secs):
    from deepfake.ingest.normalize import load_frames
    _make_video(tmp_path / "v.mp4", w, h, fps, secs)
    fr, n = load_frames(str(tmp_path / "v.mp4"))
    assert fr.shape == (16, 256, 256, 3) and fr.dtype == np.uint8 and n == 16          # same shape whatever the source format


def test_load_frames_pads_short_clips_and_reports_real_count(tmp_path):
    from deepfake.ingest.normalize import load_frames
    _make_video(tmp_path / "short.mp4", 320, 240, 8, 1)                               # 1 s at 8 fps = about 8 frames
    fr, n = load_frames(str(tmp_path / "short.mp4"))
    assert fr.shape[0] == 16 and 1 <= n < 16 and np.array_equal(fr[-1], fr[n - 1] if n > 0 else fr[-1])


def test_load_frames_window_start_beyond_clip_returns_none_frames(tmp_path):
    from deepfake.ingest.normalize import load_frames
    _make_video(tmp_path / "v.mp4", 320, 240, 8, 2)
    _, n = load_frames(str(tmp_path / "v.mp4"), start=5.0)
    assert n == 0


# ---------------------------------------------------------------- knowledge base
def test_kb_parses_every_chunk():
    chunks = G and __import__("deepfake.rag.kb", fromlist=["load_chunks"]).load_chunks()
    n = Path("docs/kb/chunks.md").read_text().count("\n## [") + Path("docs/kb/chunks.md").read_text().startswith("## [")
    assert n >= 25 and len(chunks) == n                                               # a regex bug once loaded 1 of 25
    assert len({c["id"] for c in chunks}) == n and all(len(c["text"]) > 80 and "\n## [" not in c["text"] for c in chunks)


# ---------------------------------------------------------------- guardrail
def _res(p=0.9):
    r = [ToolResult("synth_video#1", "synth_video", "t", 0.995, 0.99, [Evidence("value", "synth_video P(synthetic)=0.995", 0, 2)]),
         ToolResult("clip_univfd#2", "clip_univfd", "t", 0.2, 0.6, [Evidence("frame_range", "frame 3 P(synthetic)=0.541", 0.4, 0.5)])]
    return dict(results=r, kb=[], trace=["t"], calls=2, p=p, wall_s=0.1)


def _gen(monkeypatch, claims):
    monkeypatch.setattr(G.L, "chat_json", lambda *a, **k: {"claims": claims})
    return G.generate(_res(), claims="free")


def test_guardrail_keeps_supported_claims(monkeypatch):
    rep = _gen(monkeypatch, [{"text": "synth_video gives 0.995.", "evidence_ids": ["synth_video#1"]}])
    assert len(rep["claims"]) == 1 and rep["dropped_claims"] == []


def test_guardrail_drops_invalid_citation(monkeypatch):
    rep = _gen(monkeypatch, [{"text": "Something is wrong.", "evidence_ids": ["made_up#9"]}])
    assert rep["claims"] == [] and rep["dropped_claims"][0]["reason"] == "invalid citation"


def test_guardrail_drops_number_mismatch(monkeypatch):
    rep = _gen(monkeypatch, [{"text": "synth_video gives 0.750.", "evidence_ids": ["synth_video#1"]}])
    assert rep["dropped_claims"][0]["reason"] == "number mismatch"


def test_guardrail_drops_universal_quantifiers(monkeypatch):
    rep = _gen(monkeypatch, [{"text": "All frames have probability 0.541.", "evidence_ids": ["clip_univfd#2"]}])
    assert rep["dropped_claims"][0]["reason"] == "overgeneralisation"


def test_guardrail_drops_qualifier_mismatch(monkeypatch):
    rep = _gen(monkeypatch, [{"text": "Frame 3 shows a high synthetic probability of 0.541.", "evidence_ids": ["clip_univfd#2"]}])
    assert rep["dropped_claims"][0]["reason"] == "qualifier mismatch"


def test_verdict_is_templated_from_fusion_not_the_llm(monkeypatch):
    for p, text in ((0.9, "likely fully AI-generated"), (0.5, "inconclusive"), (0.1, "no strong evidence")):
        monkeypatch.setattr(G.L, "chat_json", lambda *a, **k: {"claims": []})
        assert G.generate(_res(p))["verdict"].startswith(text)


# ---------------------------------------------------------------- agent control flow (dummy suite, no models)
class DummySuite:
    BASE, OPTIONAL = ("a", "b"), ("c", "d", "ml_head")      # ml_head is not in the scripted preference list: must still be reachable
    ALL = BASE + OPTIONAL
    COST = {t: 1 for t in ALL}

    def __init__(self, scores): self.scores, self.ran = scores, []
    def window_features(self, path, start=0.0): return dict(start=start)
    def run_tool(self, name, f, run_id, window=0):
        self.ran.append(name); s = self.scores[name]
        return ToolResult(f"{name}#{run_id}", name, "t", s, abs(s - 0.5) * 2, [])
    def case_similarity(self, f): return 0.0
    def fuse(self, scores, cm=None): return float(np.mean([np.mean(v) for v in scores.values()]))


def _agent(scores, policy="scripted", **kw):
    from deepfake.agent.graph import Agent
    suite = DummySuite(scores); return suite, Agent(suite, policy, use_cm=False, **kw)


def test_agent_stops_when_confident():
    suite, ag = _agent(dict(a=0.99, b=0.97, c=0.9, d=0.9, ml_head=0.9))
    out = ag.analyze("x.mp4", cached=dict(start=0.0), provider=lambda k: dict(start=2.0 * k) if k < 1 else None)
    assert suite.ran == ["a", "b"] and out["calls"] == 2


def test_agent_escalates_when_uncertain_and_respects_budget():
    suite, ag = _agent(dict(a=0.5, b=0.55, c=0.5, d=0.5, ml_head=0.5), budget=3)
    out = ag.analyze("x.mp4", cached=dict(start=0.0), provider=lambda k: None)
    assert out["calls"] <= 4 and len(suite.ran) > 2                                   # escalated, then stopped by the budget


def test_run_all_policy_runs_every_tool_and_never_escalates():
    suite, ag = _agent(dict(a=0.5, b=0.5, c=0.5, d=0.5, ml_head=0.5), policy="run_all")
    out = ag.analyze("x.mp4", cached=dict(start=0.0), provider=lambda k: None)
    assert sorted(suite.ran) == ["a", "b", "c", "d", "ml_head"] and out["taken"] == []


def test_agent_rejects_undecodable_video_with_a_clear_error():
    suite, ag = _agent(dict(a=0.5, b=0.5, c=0.5, d=0.5, ml_head=0.5))
    with pytest.raises(ValueError, match="no decodable video frames"):
        ag.analyze("broken.mp4", provider=lambda k: None)
    assert suite.ran == []


# ---------------------------------------------------------------- manifest / splits
@pytest.mark.skipif(not Path("data/manifest/synthetic.csv").exists(), reason="manifest not built")
def test_manifest_splits_are_generator_disjoint():
    df = pd.read_csv("data/manifest/synthetic.csv")
    assert set(df.label) == {0, 1} and (df[df.origin == "real"].label == 0).all() and (df[df.origin == "synthetic"].label == 1).all()
    train_gens = set(df[(df.split == "train") & (df.label == 1)].generator)
    unseen = set(df[df.split == "unseen_test"].generator)
    assert not (train_gens & unseen)                                                  # held-out generators never appear in training
    assert {"Sora2", "Veo3", "Kling", "Wan2", "HunyuanVideo", "Pika", "Latte"} <= unseen
    assert (df[df.split == "unseen_test"].label == 1).all()                           # unseen_test holds fakes only; reals come from 'test'
    assert df.video_id.is_unique
