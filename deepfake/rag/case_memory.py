"""Case memory: CLIP mean-embeddings of known synthetic videos (training split only) in an embedded Qdrant collection."""
import numpy as np


class CaseMemory:
    def __init__(self, vectors: np.ndarray, labels=None):
        from qdrant_client import QdrantClient, models
        self.q = QdrantClient(":memory:")
        self.q.create_collection("cases", vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE))
        for s in range(0, len(vectors), 2000):
            self.q.upsert("cases", points=[models.PointStruct(id=s + i, vector=v.tolist(), payload={"label": (labels[s + i] if labels is not None else "known_fake")})
                                           for i, v in enumerate(vectors[s:s + 2000])])

    def nearest(self, vec: np.ndarray, k=3):
        v = vec / (np.linalg.norm(vec) + 1e-8)
        return [(h.payload["label"], float(h.score)) for h in self.q.query_points("cases", query=v.tolist(), limit=k).points]
