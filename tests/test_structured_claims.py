"""Structured report claims: the LLM selects (kind, evidence ids) and code renders the sentence, so every number must come from the
cited evidence and be bound to the right tool / frame / window. No model weights, GPU or data needed."""
import re

import pytest

from deepfake.report import generator as G
from deepfake.tools.base import Evidence, ToolResult


def _res(p=0.982):
    r = [ToolResult("clip_univfd#1", "clip_univfd", "t", 0.9994, 1.0, [Evidence("frame_range", "frame 3 P(synthetic)=1.000", 0.4, 0.5),
                                                                       Evidence("frame_range", "frame 5 P(synthetic)=0.997", 0.6, 0.7)],
                    {"window_start_s": 0.0}),
         ToolResult("synth_video#2", "synth_video", "t", 0.723, 0.45, [Evidence("value", "synth_video P(synthetic)=0.723")], {"window_start_s": 0.0}),
         ToolResult("temporal_head#3", "temporal_head", "t", 0.506, 0.01, [], {"window_start_s": 0.0}),
         ToolResult("temporal#4", "temporal", "t", 0.629, 0.26, [], {"window_start_s": 0.0}),
         ToolResult("synth_video#5", "synth_video", "t", 0.890, 0.78, [], {"window_start_s": 2.0})]
    kb = [{"id": "tool-clip-frame", "title": "Tool: CLIP frame detector", "text": "The CLIP frame detector applies a linear probe to frozen "
           "CLIP embeddings. It can also pick up content and style differences."}]
    return dict(results=r, kb=kb, trace=["t"], calls=5, p=p, wall_s=0.1)


def _gen(monkeypatch, claims, p=0.982):
    monkeypatch.setattr(G.L, "chat_json", lambda *a, **k: {"claims": claims})
    return G.generate(_res(p))


def _numbers_bound(text, res):
    """Every decimal in a rendered claim is a value of the evidence (3 dp) and none is a rounding of a different value."""
    allowed = {f"{res['p']:.3f}"} | {f"{r.score:.3f}" for r in res["results"]} | {f"{r.confidence:.2f}" for r in res["results"]} \
        | {v for r in res["results"] for e in r.evidence for v in re.findall(r"=(\d\.\d+)", e.detail)} | {"0.5"}
    return all(x in allowed for x in re.findall(r"\d+\.\d+", text))


def test_structured_is_the_default_and_renders_from_evidence(monkeypatch):
    rep = _gen(monkeypatch, [{"kind": "fusion", "evidence_ids": ["fusion#1"]}, {"kind": "tool_score", "evidence_ids": ["synth_video#2"]}])
    assert rep["claim_mode"] == "structured" and [c["text"] for c in rep["claims"]] == [
        "The calibrated fusion of the tool scores gives a probability of full AI generation of 0.982.",
        "synth_video gives P(synthetic) = 0.723, confidence 0.45."]


def test_values_are_bound_to_the_cited_tool_and_window(monkeypatch):
    # the three kept-unfaithful free-text claims of the held-out test (README 6.12) cannot be expressed: a value is always the cited one
    rep = _gen(monkeypatch, [{"kind": "tool_score", "evidence_ids": ["temporal#4"]}, {"kind": "tool_score", "evidence_ids": ["synth_video#5"]},
                             {"kind": "window_change", "evidence_ids": ["synth_video#5", "synth_video#2"]}])
    t = [c["text"] for c in rep["claims"]]
    assert t[0].startswith("temporal gives P(synthetic) = 0.629") and "0.506" not in t[0]
    assert "window starting at 2 s" in t[1] and "0.890" in t[1]
    assert t[2] == "synth_video gives 0.723 in the window starting at 0 s and 0.890 in the window starting at 2 s."


def test_listed_frames_never_generalise(monkeypatch):
    rep = _gen(monkeypatch, [{"kind": "listed_frames", "evidence_ids": ["clip_univfd#1"]}])
    t = rep["claims"][0]["text"]
    assert "1.000 (frame 3)" in t and "0.997 (frame 5)" in t and "other frames are not listed" in t
    assert not G.UNIVERSAL.search(t) and "0.999" not in t                  # no rounding drift onto the frames


def test_comparison_counts_are_computed_not_written(monkeypatch):
    rep = _gen(monkeypatch, [{"kind": "tool_comparison", "evidence_ids": ["clip_univfd#1", "temporal_head#3", "temporal#4"]}])
    assert rep["claims"][0]["text"].startswith("3 of the 3 cited tool results score at or above 0.5")


def test_malformed_selections_are_dropped_with_a_reason(monkeypatch):
    rep = _gen(monkeypatch, [{"kind": "tool_score", "evidence_ids": ["made_up#9"]},
                             {"kind": "window_change", "evidence_ids": ["synth_video#2", "temporal#4"]},
                             {"kind": "listed_frames", "evidence_ids": ["synth_video#2"]},
                             {"kind": "fusion", "evidence_ids": ["fusion#1"]}, {"kind": "fusion", "evidence_ids": ["fusion#1"]},
                             {"kind": "verdict", "evidence_ids": ["fusion#1"]}])
    assert [d["reason"] for d in rep["dropped_claims"]] == ["invalid citation", "structure", "structure", "duplicate", "invalid kind"]
    assert len(rep["claims"]) == 1


def test_background_quotes_the_knowledge_base(monkeypatch):
    rep = _gen(monkeypatch, [{"kind": "background", "evidence_ids": ["tool-clip-frame", "clip_univfd#1"]}])
    assert rep["claims"][0]["text"] == "Background (Tool: CLIP frame detector): The CLIP frame detector applies a linear probe to frozen CLIP embeddings."


@pytest.mark.parametrize("p", [0.03, 0.5, 0.982])
def test_every_possible_claim_is_faithful(monkeypatch, p):
    """Exhaustive: every kind with every valid citation combination renders only bound evidence values and no verdict language."""
    import itertools
    res = _res(p); ids = [r.id for r in res["results"]]
    combos = [["fusion#1"]] + [[i] for i in ids] + [list(c) for n in (2, 3, 4) for c in itertools.combinations(ids, n)] + [["tool-clip-frame", i] for i in ids]
    ev = G._evidence_table(res, p); n = 0
    for kind in G.KINDS:
        for c in combos:
            text, reason = G.render({"kind": kind, "evidence_ids": c}, res, ev)
            if text is None: continue
            n += 1
            assert _numbers_bound(text, res), text
            assert not G._overreach(text) and not G.UNIVERSAL.search(text), text
            if kind != "background":                                    # 0.5 in a comparison is the fixed threshold, not a value
                assert G._numbers_ok({"text": text.replace("at or above 0.5", "at or above half"), "evidence_ids": c}, ev), text
    assert n > 30


def test_without_llm_a_default_selection_is_rendered():
    rep = G.generate(_res(), use_llm=False)
    assert [c["kind"] for c in rep["claims"]] == ["fusion", "tool_score", "tool_comparison", "listed_frames"] and rep["dropped_claims"] == []
