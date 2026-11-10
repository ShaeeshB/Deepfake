"""Forensic knowledge base: markdown chunks -> Qdrant (embedded) dense index + BM25, fused with reciprocal rank fusion."""
import re
from pathlib import Path

import numpy as np

KB_PATH = Path("docs/kb/chunks.md")


def load_chunks(path=KB_PATH):
    out = []
    for m in re.finditer(r"^## \[(?P<id>[^\]]+)\] (?P<title>[^\n]+)\n(?P<text>.+?)(?=\n## \[|\Z)", Path(path).read_text(), re.S | re.M):
        out.append(dict(id=m["id"], title=m["title"], text=m["text"].strip()))
    return out


def _tok(s): return re.findall(r"[a-z0-9]+", s.lower())


class Retriever:
    def __init__(self, chunks=None, model="BAAI/bge-small-en-v1.5"):
        from qdrant_client import QdrantClient, models
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer
        self.chunks = chunks or load_chunks()
        self.enc = SentenceTransformer(model, device="cpu")
        vecs = self.enc.encode([c["title"] + ". " + c["text"] for c in self.chunks], normalize_embeddings=True)
        self.q = QdrantClient(":memory:")
        self.q.create_collection("kb", vectors_config=models.VectorParams(size=vecs.shape[1], distance=models.Distance.COSINE))
        self.q.upsert("kb", points=[models.PointStruct(id=i, vector=v.tolist(), payload={"id": c["id"]}) for i, (c, v) in enumerate(zip(self.chunks, vecs))])
        self.bm25 = BM25Okapi([_tok(c["title"] + " " + c["text"]) for c in self.chunks])

    def dense(self, query, k=10):
        v = self.enc.encode([query], normalize_embeddings=True)[0].tolist()
        return [h.id for h in self.q.query_points("kb", query=v, limit=k).points]

    def sparse(self, query, k=10):
        return list(np.argsort(-self.bm25.get_scores(_tok(query)))[:k])

    def search(self, query, k=3, mode="bm25"):
        """mode: bm25 (default: best on both the authored queries and the queries the agent issues, README §6.6), dense, hybrid (RRF)."""
        if mode == "dense": ranked = self.dense(query)
        elif mode == "bm25": ranked = self.sparse(query)
        else:
            score = {}
            for lst in (self.dense(query), self.sparse(query)):
                for r, i in enumerate(lst): score[i] = score.get(i, 0) + 1 / (60 + r)
            ranked = sorted(score, key=score.get, reverse=True)
        return [dict(self.chunks[int(i)]) for i in ranked[:k]]
