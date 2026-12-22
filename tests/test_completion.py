"""Tests for the calibration, guardrail binding / overreach rules, HTTP API, fusion-subset selection and the data-assignment helpers
of the training scripts. None of them needs model weights, a GPU or downloaded data."""
import json, math, re, time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deepfake import calibrate as C
from deepfake.report import generator as G
from deepfake.tools.fusion_select import select_subset


# ---------------------------------------------------------------- per-domain calibration
def test_conformal_threshold_controls_false_positive_rate():
    rng = np.random.default_rng(0); fpr = []
    for _ in range(300):
        cal, test = rng.beta(2, 2, 60), rng.beta(2, 2, 2000)       # exchangeable real-clip probabilities from one domain
        t = C.conformal_threshold(cal, alpha=0.1); fpr.append(np.mean(C.logit(test) > t))
    assert np.mean(fpr) <= 0.1 + 0.01                             # marginal guarantee: expected FPR <= alpha


def test_too_few_calibration_clips_never_flags_and_warns():
    cal = C.fit([0.2, 0.9, 0.4], alpha=0.05, name="x")
    assert math.isinf(cal["logit_threshold"]) and cal["prob_threshold"] == 1.0 and "warning" in cal
    assert C.adjust(0.999, cal) == 0.0


def test_adjust_maps_threshold_to_half_and_is_monotone():
    cal = C.fit(np.linspace(0.05, 0.95, 99), alpha=0.1, name="x")
    assert abs(C.adjust(cal["prob_threshold"], cal) - 0.5) < 1e-6
    ps = np.linspace(0.01, 0.99, 50); adj = [C.adjust(p, cal) for p in ps]
    assert all(b >= a for a, b in zip(adj, adj[1:])) and C.adjust(0.7, None) == 0.7


def test_calibration_round_trip(tmp_path):
    cal = C.fit(np.linspace(0.01, 0.6, 40), 0.05, "phones", fake_probs=[0.99, 0.97, 0.3])
    p = C.save(cal, tmp_path); assert C.load(str(p)) == cal and C.load("phones", tmp_path) == cal
    assert cal["expected_recall"] == 2 / 3 and cal["recall_at_0.5"] == 2 / 3 and "recall_warning" not in cal


def test_recall_warning_when_domain_looks_fake():
    reals = np.linspace(0.6, 0.97, 40)                                          # a domain whose reals score high
    cal = C.fit(reals, 0.05, "stock", fake_probs=np.r_[np.full(8, 0.9), np.full(2, 0.99)])
    assert cal["expected_recall"] == 0.2 and cal["recall_at_0.5"] == 1.0 and "20%" in cal["recall_warning"]
    rep = G.generate(dict(p=0.9, results=[], trace=[], calls=1, wall_s=0.1), use_llm=False, calibration=cal)
    assert rep["calibration"]["expected_recall"] == 0.2 and "Warning:" in G.to_markdown(rep)


def test_reference_fakes_only_for_the_model_they_were_made_with(tmp_path):
    m = tmp_path / "m.joblib"; m.write_bytes(b"model a")
    (tmp_path / "reference_m.json").write_text(json.dumps({"model_sha256": C.model_sha256(m), "probs": [0.9], "description": "d"}))
    assert C.reference_fakes(m, tmp_path)["probs"] == [0.9]
    m.write_bytes(b"model b"); assert C.reference_fakes(m, tmp_path) is None
    assert C.reference_fakes(tmp_path / "other.joblib", tmp_path) is None


def test_analyze_refuses_calibration_from_another_model(tmp_path, monkeypatch):
    from deepfake import cli
    m = tmp_path / "m.joblib"; m.write_bytes(b"model a"); monkeypatch.setenv("DEEPFAKE_MODEL", str(m))
    cal = dict(C.fit(np.linspace(0.01, 0.6, 40), 0.05, "phones"), model="other.joblib", model_sha256="0" * 64)
    with pytest.raises(ValueError, match="recalibrate"): cli.analyze("v.mp4", calibration=cal, agent=object())


# ---------------------------------------------------------------- guardrail rules 5 and 6
def _ev(texts):
    return {k: dict(text=v, nums=[float(x) for x in re.findall(r"\d+(?:\.\d+)?", v)]) for k, v in texts.items()}


EV = _ev({"clip_univfd#1": "clip_univfd score=0.004 confidence=0.99; clip_univfd P(synthetic)=0.004; frame 6 P(synthetic)=0.082; "
                          "frame 15 P(synthetic)=0.013; frame 2 P(synthetic)=0.012",
          "synth_video#2": "synth_video score=0.960 confidence=0.92; synth_video P(synthetic)=0.960",
          "fusion#1": "calibrated fusion probability of full AI generation = 0.010"})


@pytest.mark.parametrize("text, ids, ok", [
    ("Frame 6 has a synthetic probability of 0.082.", ["clip_univfd#1"], True),
    ("Frame 15 has a synthetic probability of 0.082.", ["clip_univfd#1"], False),              # value of another frame
    ("The clip_univfd score is 0.004 with a synthetic probability of 0.004 at frame 6, 0.013 at frame 15.", ["clip_univfd#1"], False),
    ("Frames 15 and 2 have synthetic probabilities of 0.013 and 0.012.", ["clip_univfd#1"], True),
    ("Frame 9 has a synthetic probability of 0.013.", ["clip_univfd#1"], False),              # frame not in the evidence
    ("The synth_video detector assigns 0.960 with 92% confidence.", ["synth_video#2"], True),
    ("The synth_video detector assigns 0.960 with a confidence of 0.96.", ["synth_video#2"], False),   # probability given as confidence
    ("The synth_video detector reports a probability of 0.92.", ["synth_video#2"], False),     # confidence given as probability
    ("The ml_univfd detector assigns 0.960.", ["synth_video#2"], False),                       # tool named but not cited
])
def test_binding_rule(text, ids, ok):
    assert G._binding_ok({"text": text, "evidence_ids": ids}, EV) is ok


@pytest.mark.parametrize("text, bad", [("The ml_univfd detector confirms 100% synthetic probability.", True),
                                       ("This proves the clip was generated.", True), ("The video is AI-generated.", True),
                                       ("The detector assigns a 1.000 probability that the video is synthetic.", False),
                                       ("The synth_video detector assigns a synthetic probability of 0.960.", False)])
def test_overreach_rule(text, bad):
    assert G._overreach(text) is bad


def test_report_verdict_uses_domain_adjusted_probability(monkeypatch):
    res = dict(p=0.9, results=[], trace=[], calls=3, wall_s=0.1)
    plain = G.generate(res, use_llm=False)
    cal = C.fit(np.r_[np.full(30, 0.95), np.full(10, 0.2)], alpha=0.1, name="stock")    # a domain whose reals score ~0.95
    adj = G.generate(res, use_llm=False, calibration=cal)
    assert plain["verdict"].startswith("likely") and not adj["verdict"].startswith("likely")
    assert adj["probability"] == plain["probability"] == 0.9 and adj["calibration"]["name"] == "stock"
    assert "Domain-adjusted probability" in G.to_markdown(adj)


# ---------------------------------------------------------------- HTTP API
def test_api_job_lifecycle_and_validation():
    from fastapi.testclient import TestClient
    from deepfake.api import create_app
    seen = []

    def fake(path, policy, llm_report, calibration):
        seen.append((open(path, "rb").read(), policy, llm_report, calibration))
        if policy == "run_all": raise RuntimeError("boom")
        return {"verdict": "inconclusive", "probability": 0.5}
    c = TestClient(create_app(analyzer=fake))
    assert c.get("/v1/health").json()["status"] == "ok"
    r = c.post("/v1/jobs", files={"file": ("a.mp4", b"abc")}, data={"policy": "scripted", "calibration": "phones"})
    assert r.status_code == 202; jid = r.json()["id"]
    for _ in range(100):
        j = c.get(f"/v1/jobs/{jid}").json()
        if j["status"] in ("done", "error"): break
        time.sleep(0.02)
    assert j["status"] == "done" and j["result"]["probability"] == 0.5 and seen[0] == (b"abc", "scripted", False, "phones")
    bad = c.post("/v1/jobs", files={"file": ("a.mp4", b"abc")}, data={"policy": "run_all"}).json()["id"]
    for _ in range(100):
        j = c.get(f"/v1/jobs/{bad}").json()
        if j["status"] in ("done", "error"): break
        time.sleep(0.02)
    assert j["status"] == "error" and "boom" in j["error"]
    assert c.post("/v1/jobs", files={"file": ("a.mp4", b"abc")}, data={"policy": "nope"}).status_code == 422
    assert c.post("/v1/jobs", files={"file": ("a.mp4", b"")}).status_code == 422
    assert c.get("/v1/jobs/unknown").status_code == 404 and len(c.get("/v1/jobs").json()) == 2


# ---------------------------------------------------------------- training-script helpers
def test_select_subset_prefers_informative_tools_and_smaller_ties():
    rng = np.random.default_rng(1); n = 800; y = rng.integers(0, 2, n); fold = rng.integers(0, 4, n)
    sig = lambda s: 1 / (1 + np.exp(-s))
    oof = {"a": sig(2.5 * (2 * y - 1) + rng.normal(0, 1.5, n)), "b": sig(2.0 * (2 * y - 1) + rng.normal(0, 1.5, n)),
           "noise1": rng.uniform(0.01, 0.99, n), "noise2": rng.uniform(0.01, 0.99, n)}
    best, scores = select_subset(oof, y, fold, ("a",), ("b", "noise1", "noise2"))
    assert "b" in best and len(scores) == 8 and scores[best] >= max(scores.values()) - 0.001
    assert best == min((t for t in scores if scores[t] >= max(scores.values()) - 0.001), key=len)


def test_augmentation_rows_are_disjoint_and_frozen():
    from scripts.extract_augml import aug_rows
    ids = [f"v{i}" for i in range(3000)]
    df = pd.DataFrame(dict(video_id=ids, label=[i % 2 for i in range(3000)], split="train",
                           source_dataset=["genvideo"] * 2000 + ["pexels"] * 500 + ["epic"] * 500))
    df.loc[2900:, "source_dataset"] = "genvidbench"
    base, noise = aug_rows(df, "base"), aug_rows(df, "noise")
    assert not set(base) & set(noise)
    assert all(df.source_dataset[i] == "genvideo" for i in base)                      # real2 / real3 rows never get base copies
    assert all(df.source_dataset[i] not in ("epic", "genvidbench") for i in noise)    # later sources never get noise copies
    assert 0.4 < len(base) / 2000 < 0.6 and 0.12 < len(noise) / 2500 < 0.22


def test_new_source_split_is_deterministic_and_balanced():
    from scripts.extract_real2 import new_source_split
    paths = [f"data/raw/real2/x/{i}.mp4" for i in range(2000)]
    s = [new_source_split(p) for p in paths]
    assert s == [new_source_split(p) for p in paths] and set(s) == {"train", "test2"} and 0.45 < s.count("train") / 2000 < 0.55


def test_robustness_unseen_perturbations_exist():
    from scripts.robustness import PERT
    from scripts.robustness2 import EXTRA, UNSEEN
    assert UNSEEN <= set(PERT) | set(EXTRA) and not UNSEEN & {"h264_crf35", "h264_crf28", "resize_0.5x", "crop_80%", "double_comp"}


def test_append_sources_is_idempotent_and_keeps_row_order(tmp_path, monkeypatch):
    import scripts.append_sources as A
    man = tmp_path / "m.csv"
    pd.DataFrame(dict(video_id=["a", "b"], path=["p/a.mp4", "p/b.mp4"], origin="real", label=0, generator="real", source_dataset="genvideo", split="train")).to_csv(man, index=False)
    monkeypatch.setattr(A, "MAN", man)
    rows = pd.DataFrame(dict(path=["q/c.mp4", "p/a.mp4", "q/d.mp4"], source_dataset="epic", label=0, generator="real", split=["train", "train", "test2"]))
    df1 = A.append(rows); df2 = A.append(rows)
    assert list(df1.path) == ["p/a.mp4", "p/b.mp4", "q/c.mp4", "q/d.mp4"] and df2.equals(pd.read_csv(man)) and len(df2) == 4
    assert list(df1.columns) == ["video_id", "path", "origin", "label", "generator", "source_dataset", "split"] and df1.video_id[2] == "epic/c.mp4"


# ---------------------------------------------------------------- evaluation helpers (scripts/)
def _script(name):
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_inuse_retrieval_relevance_rule_matches_agent_queries():
    from deepfake.agent.policy import findings_query
    R = _script("eval_retrieval_inuse")
    q = findings_query({"scores": {"clip_univfd": [0.9], "ml_head": [0.8, 0.7], "frequency": [0.1], "temporal": [0.5]}, "p": 0.55})
    assert R.named_tools(q) == {"clip_univfd", "ml_head", "frequency"}          # the 0.5 tool is neither high nor low
    assert R.gold(q) == {"tool-clip-frame", "tool-ml-head", "tool-frequency", "policy-uncertain"}
    q2 = findings_query({"scores": {"synth_video": [0.95]}, "p": 0.9})
    assert R.gold(q2) == {"tool-synth-video"}                                    # confident: no uncertainty-policy chunk


def test_inuse_retrieval_gold_chunks_exist_in_kb():
    from deepfake.rag.kb import load_chunks
    R = _script("eval_retrieval_inuse"); ids = {c["id"] for c in load_chunks()}
    assert set(R.TOOL_CHUNK.values()) | {"policy-uncertain"} <= ids


def test_logo_ci_balanced_accuracy():
    L = _script("logo_ci")
    y = np.array([1, 1, 1, 0, 0]); p = np.array([0.9, 0.6, 0.2, 0.1, 0.7])
    assert math.isclose(L.bal(y, p), 0.5 * (2 / 3 + 1 / 2))


@pytest.mark.parametrize("reports,ann", [("runs/archive_v1/reports2", "runs/report_faithfulness_annotations.csv"),
                                         ("runs/reports3", "runs/report_faithfulness_annotations_reports3.csv"),
                                         ("runs/reports4", "runs/report_faithfulness_annotations_reports4.csv")])
def test_faithfulness_annotations_cover_every_claim(reports, ann):
    if not Path(ann).exists(): pytest.skip("annotations not present")
    a = pd.read_csv(ann, dtype={"report": str})
    claims = [(f.stem, c["text"]) for f in sorted(Path(reports).glob("*.json"))
              for c in (lambda r: r["claims"] + r["dropped_claims"])(json.loads(f.read_text()))]
    assert sorted(claims) == sorted(zip(a.report, a.claim))
    assert set(a.label) <= {"faithful", "unsupported", "wrong", "overclaim"}


def _ev(text):
    return {"clip_univfd#1": {"text": text, "nums": [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]}}


CLIP_EV = "clip_univfd score=0.022 confidence=0.96; clip_univfd P(synthetic)=0.022; frame 8 P(synthetic)=0.126; frame 1 P(synthetic)=0.113; frame 4 P(synthetic)=0.110"


@pytest.mark.parametrize("text,ok", [
    ("The clip_univfd score of 0.022 with a P(synthetic) of 0.022 at frame 8 indicates a low synthetic probability.", False),   # clip score bound to a frame
    ("Frame 8 has a synthetic probability of 0.126, as reported in clip_univfd#1.", True),
    ("The clip_univfd tool assigns 0.126 to frame 8.", True)])
def test_binding_rule_checks_values_written_before_a_frame(text, ok):
    assert G._binding_ok({"text": text, "evidence_ids": ["clip_univfd#1"]}, _ev(CLIP_EV)) is ok


def test_revised_quantifier_overreach_and_moderate_rules():
    assert G.UNIVERSAL.search("and all sampled frames have a synthetic probability of 0.000")
    assert not G.UNIVERSAL.search("frames 6, 7 and 13 have a synthetic probability of 0.001")
    assert G._overreach("The frequency detector assigns 0.912, indicating strong evidence of synthetic generation.")
    assert not G._overreach("The frequency detector assigns a synthetic probability of 0.912.")
    ev = {"synth_video#2": {"text": "synth_video score=0.072 confidence=0.86", "nums": [0.072, 0.86]}}
    assert not G._qualifier_ok({"text": "A score of 0.072 suggests a moderate synthetic likelihood.", "evidence_ids": ["synth_video#2"]}, ev)
    assert G._qualifier_ok({"text": "A score of 0.45 suggests a moderate synthetic likelihood.", "evidence_ids": ["synth_video#2"]}, ev)


def test_scan_summary_persistence_rule():
    from deepfake.cli import scan_summary
    w = lambda *ps: [dict(start=2.0 * i, end=2.0 * i + 2, p=p) for i, p in enumerate(ps)]
    s = scan_summary(w(0.1, 0.7, 0.2, 0.6))                    # two isolated hits: flagged windows, not persistent
    assert s["windows_flagged"] == 2 and s["first_flagged_s"] == 2.0 and not s["persistent"] and s["max_probability"] == 0.7
    assert scan_summary(w(0.1, 0.2, 0.8, 0.9))["persistent"]      # consecutive hits after the opening
    assert scan_summary(w(0.9))["persistent"] and not scan_summary(w(0.4))["persistent"]
    assert scan_summary(w(0.1, 0.2))["first_flagged_s"] is None


def test_binding_rule_reads_written_out_tool_names():
    from deepfake.report.generator import _binding_ok
    ev = {"temporal_head#4": dict(text="temporal_head score=0.001 confidence=1.00; temporal_head P(synthetic)=0.001", nums=[0.001, 1.0, 0.001]),
          "temporal#7": dict(text="temporal score=0.629 confidence=0.26; temporal P(synthetic)=0.629", nums=[0.629, 0.26, 0.629]),
          "tool-ml-probe": dict(text="Tool: multi-layer CLIP probe: The multi-layer probe (ml_univfd) applies a linear probe ...", nums=[])}
    ok = lambda text, ids: _binding_ok(dict(text=text, evidence_ids=ids), ev)
    assert ok("The temporal head detector reports a synthetic probability of 0.001 with 100% confidence.", ["temporal_head#4"])
    assert not ok("The temporal head detects a synthetic probability of 0.506.", ["temporal#7"])        # temporal head is not the temporal tool
    assert not ok("The temporal tool reports a score of 0.001.", ["temporal_head#4"])
    assert ok("The multi-layer CLIP probe (ml_univfd) analyzes intermediate CLIP layers.", ["tool-ml-probe"])  # named by the cited KB entry
