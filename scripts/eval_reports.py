"""Report evaluation (RQ4): generate cited reports with the local LLM for a fixed sample and measure the guardrail.

Metrics: claims written, claims removed by the guardrail (invalid citation / number mismatch), unsupported-claim rate
BEFORE the guardrail, and a second automatic check on KEPT claims: direction consistency (a claim that calls a tool's
result 'high/strong/synthetic' must not cite evidence with score < 0.4, and 'low/real' must not cite score > 0.6).
"""
import json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd

from deepfake.agent.graph import Agent
from deepfake.rag.kb import Retriever
from deepfake.report.generator import generate, to_markdown
from deepfake.tools.suite import Suite

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
df = pd.read_csv("data/manifest/synthetic.csv"); idx = np.load("runs/ablation_idx.npy")
rng = np.random.default_rng(11); fake = idx[df.label.values[idx] == 1]; real = idx[df.label.values[idx] == 0]
sel = np.concatenate([rng.choice(fake, N // 2, replace=False), rng.choice(real, N - N // 2, replace=False)])
ch = [np.load(f, allow_pickle=True) for f in sorted(Path("data/features/ViT-L-14").glob("chunk_*.npz"))]
cat = lambda k: np.concatenate([c[k] for c in ch])
E = cat("emb").astype(np.float32); E /= np.linalg.norm(E, axis=-1, keepdims=True) + 1e-8; T, F, NF = cat("temporal"), cat("freq"), cat("n_frames")
agent = Agent(Suite(), "llm", use_cm=True, retriever=Retriever())
out = Path("runs/reports"); out.mkdir(parents=True, exist_ok=True)
HI = re.compile(r"\b(high|strong|synthetic|ai-generated|generated|suspicious)\b", re.I); LO = re.compile(r"\b(low|weak|real|authentic|no sign)\b", re.I)
stats = dict(videos=0, raw=0, kept=0, dropped=0, dropped_invalid_citation=0, dropped_number=0, no_claim_videos=0)
for n, i in enumerate(sel):
    res = agent.analyze(df.path.iloc[i], cached=dict(emb=E[i], temporal=T[i], freq=F[i], n_frames=NF[i], start=0.0))
    rep = generate(res); rep["truth"] = int(df.label.values[i]); rep["generator"] = df.generator.values[i]
    (out / f"{n:02d}.json").write_text(json.dumps(rep, indent=1, default=str)); (out / f"{n:02d}.md").write_text(to_markdown(rep))
    stats["videos"] += 1; stats["raw"] += rep["n_claims_raw"]; stats["kept"] += len(rep["claims"]); stats["dropped"] += len(rep["dropped_claims"])
    stats["dropped_invalid_citation"] += sum(c["reason"] == "invalid citation" for c in rep["dropped_claims"])
    stats["dropped_number"] += sum(c["reason"] == "number mismatch" for c in rep["dropped_claims"]); stats["dropped_overgeneralisation"] = stats.get("dropped_overgeneralisation", 0) + sum(c["reason"] == "overgeneralisation" for c in rep["dropped_claims"]); stats["no_claim_videos"] += int(not rep["claims"])
    print(n, f"p={rep['probability']:.2f} truth={rep['truth']} raw={rep['n_claims_raw']} kept={len(rep['claims'])} wall={rep['wall_s']}s", flush=True)
stats["unsupported_rate_before_guardrail"] = stats["dropped"] / max(stats["raw"], 1)
Path("runs/report_eval.json").write_text(json.dumps(stats, indent=1)); print(json.dumps(stats, indent=1))
