"""Retrieval on the queries the agent actually issues (README §6.6), as opposed to the 24 queries authored with the knowledge base.

For every held-out clip of the system split, the agent's knowledge-base query is rebuilt from that clip's tool scores and fused
probability exactly as at run time (deepfake.agent.policy.findings_query). Relevance follows a fixed rule, written down before
looking at retrieval results: the chunks describing each tool named in the query, plus the uncertainty policy when the query says
the probability is uncertain. Reported per retriever: hit@3 (at least one relevant chunk in the top 3), precision@3 (share of the
top 3 that is relevant) and coverage@3 (share of the relevant chunks retrieved), over all clips and over the distinct queries.

  python scripts/eval_retrieval_inuse.py [runs/system2_scores_seed0.npz]   -> runs/retrieval_inuse.json
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from deepfake.agent.policy import findings_query
from deepfake.rag.kb import Retriever
from deepfake.tools.system2 import ALL

TOOL_CHUNK = {"clip_univfd": "tool-clip-frame", "synth_video": "tool-synth-video", "temporal_head": "tool-temporal-head", "ml_univfd": "tool-ml-probe",
              "ml_head": "tool-ml-head", "temporal": "tool-temporal-stats", "frequency": "tool-frequency"}


def named_tools(query):
    """Tools named in a findings query: 'high synthetic scores from a, b; low scores from c; <state>'."""
    return {t.strip() for part in query.split("; ") if " from " in part for t in part.split(" from ", 1)[1].split(",")}


def gold(query):
    g = {TOOL_CHUNK[t] for t in named_tools(query) if t in TOOL_CHUNK}
    if "uncertain" in query: g.add("policy-uncertain")
    return g


if __name__ == "__main__":
    f = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/system2_scores_seed0.npz")
    z = np.load(f if f.exists() else "runs/system2_cache_noise.npz")
    queries = [findings_query({"scores": {t: [float(z[f"S_{t}"][i])] for t in ALL}, "p": float(z["S_fusion_all"][i])}) for i in range(len(z["held"]))]
    ret = Retriever(); out = {"clips": len(queries), "distinct_queries": len(set(queries))}
    for mode in ("dense", "bm25", "hybrid"):
        cache = {q: [c["id"] for c in ret.search(q, k=3, mode=mode)] for q in set(queries)}
        per = {q: (len(gold(q) & set(ids)) > 0, len(gold(q) & set(ids)) / 3, len(gold(q) & set(ids)) / max(len(gold(q)), 1)) for q, ids in cache.items()}
        allc = np.array([per[q] for q in queries]); dist = np.array(list(per.values()))
        out[mode] = {"hit@3": float(allc[:, 0].mean()), "precision@3": float(allc[:, 1].mean()), "coverage@3": float(allc[:, 2].mean()),
                     "distinct_hit@3": float(dist[:, 0].mean()), "distinct_precision@3": float(dist[:, 1].mean())}
        print(mode, {k: round(v, 3) for k, v in out[mode].items()}, flush=True)
    ex = sorted(set(queries), key=queries.count, reverse=True)[:5]
    out["most_common_queries"] = [{"query": q, "count": queries.count(q), "gold": sorted(gold(q)),
                                   "hybrid_top3": [c["id"] for c in ret.search(q, k=3, mode="hybrid")]} for q in ex]
    Path("runs/retrieval_inuse.json").write_text(json.dumps(out, indent=1))
