"""Report evaluation (RQ4): Qwen3-4B on GPU writes cited reports for held-out clips; guardrail statistics.

  python scripts/eval_reports2.py 30                         # original sample (seed 11) -> runs/reports2/, runs/report_eval2.json
  python scripts/eval_reports2.py 30 21 runs/reports3        # a fresh sample that excludes the original clips, with new-source reals
                                                             # -> runs/reports3/, runs/report_eval_reports3.json
  python scripts/eval_reports2.py 30 31 runs/reports4        # a third sample excluding both -> runs/reports4/ (held-out test of the
                                                             # guardrail as revised after labelling reports3)
  python scripts/eval_reports2.py 30 41 runs/reports5        # a fourth sample, structured claims (the default; REPORT_CLAIMS=free for
                                                             # the free-text design) -> runs/reports5/
"""
import json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from deepfake.agent.graph import Agent
from deepfake.rag.kb import Retriever
from deepfake.report.generator import generate, to_markdown
from deepfake.tools.suite2 import Suite2
from deepfake.tools.system2 import Data

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 11; OUT = Path(sys.argv[3] if len(sys.argv) > 3 else "runs/reports2")
CLAIMS = os.environ.get("REPORT_CLAIMS", "structured")   # "free" reproduces reports2-4 (free-text claims + pattern guardrail)
d = Data(); df = d.df; HELD = ["Sora2", "Veo3", "Latte", "Wan2"]; rng = np.random.default_rng(7)
idx = np.concatenate([rng.choice(np.where(df.generator.values == g)[0], 25, replace=False) for g in HELD] +
                     [rng.choice(np.where((d.y == 0) & (d.sp == "test"))[0], 100, replace=False)])
r2 = np.random.default_rng(11); sel = np.concatenate([r2.choice(idx[d.y[idx] == 1], N // 2, replace=False), r2.choice(idx[d.y[idx] == 0], N - N // 2, replace=False)])
def fresh(seed, used):
    """Fresh clips: held-out generators, GenVideo test reals and new-source test2 reals, none in `used`."""
    r3 = np.random.default_rng(seed)
    fakes = np.array([i for i in np.where(np.isin(df.generator.values, HELD))[0] if i not in used])
    reals = np.array([i for i in np.where((d.y == 0) & np.isin(d.sp, ["test", "test2"]))[0] if i not in used])
    return np.concatenate([r3.choice(fakes, N // 2, replace=False), r3.choice(reals, N - N // 2, replace=False)])


if SEED != 11:                      # each later sample (21 -> reports3, 31 -> reports4, ...) also excludes every earlier sample's clips
    used = set(sel.tolist())
    for prev in [s for s in (21, 31, 41, 51, 61) if s < SEED]: used |= set(fresh(prev, used).tolist())
    sel = fresh(SEED, used)


def feats(i, k):
    if k == 0:
        return dict(emb=dict(clip=d.bank["clip"]["w0"][i].astype(np.float32), ml=d.bank["ml"]["w0"][i].astype(np.float32)),
                    temporal=d.hand["temporal"][i], freq=d.hand["freq"][i], n_frames=16, start=0.0)
    w = ("w0", "w2")[k] if k < 2 else None
    return dict(emb=dict(clip=d.bank["clip"][w][i].astype(np.float32)), n_frames=16, start=2.0 * k) if w and d.valid[w][i] else None


agent = Agent(Suite2(), "llm", use_cm=True, retriever=Retriever())
out = OUT; out.mkdir(parents=True, exist_ok=True)
st = dict(videos=0, raw=0, kept=0, dropped=0, dropped_invalid_citation=0, dropped_number=0, dropped_overgeneralisation=0, dropped_qualifier=0,
          dropped_binding=0, dropped_overreach=0, no_claim_videos=0, llm_seconds=0.0)
for n, i in enumerate(sel):
    res = agent.analyze(df.path.iloc[i], cached=feats(i, 0), provider=lambda k, i=i: feats(i, k))
    t0 = time.time(); rep = generate(res, claims=CLAIMS); st["llm_seconds"] += time.time() - t0
    rep["truth"] = int(d.y[i]); rep["generator"] = df.generator.values[i]
    (out / f"{n:02d}.json").write_text(json.dumps(rep, indent=1, default=str)); (out / f"{n:02d}.md").write_text(to_markdown(rep))
    st["videos"] += 1; st["raw"] += rep["n_claims_raw"]; st["kept"] += len(rep["claims"]); st["dropped"] += len(rep["dropped_claims"]); st["no_claim_videos"] += int(not rep["claims"])
    for c in rep["dropped_claims"]:
        k = "dropped_" + {"invalid citation": "invalid_citation", "number mismatch": "number", "overgeneralisation": "overgeneralisation",
                          "qualifier mismatch": "qualifier", "binding mismatch": "binding", "verdict overreach": "overreach"}.get(c["reason"], c["reason"].replace(" ", "_"))
        st[k] = st.get(k, 0) + 1
    print(n, f"p={rep['probability']:.2f} truth={rep['truth']} raw={rep['n_claims_raw']} kept={len(rep['claims'])} llm={time.time()-t0:.1f}s", flush=True)
st["unsupported_rate_before_guardrail"] = st["dropped"] / max(st["raw"], 1); st["mean_report_seconds"] = st["llm_seconds"] / max(st["videos"], 1)
Path("runs/report_eval2.json" if SEED == 11 else f"runs/report_eval_{OUT.name}.json").write_text(json.dumps(st, indent=1)); print(json.dumps(st, indent=1))
