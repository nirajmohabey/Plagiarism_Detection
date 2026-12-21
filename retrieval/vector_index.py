from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from privacy.store import load_encrypted, save_encrypted

logger = logging.getLogger(__name__)


def _l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.maximum(n, 1e-12)
    return x / n


class VectorIndex:
    """FAISS inner-product on L2-normalized vectors (= cosine similarity), or sklearn brute-force."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self._cfg = config
        self._backend_requested = str(config["retrieval"].get("backend", "faiss")).lower()
        self._backend_effective = self._backend_requested
        self._emb: np.ndarray | None = None
        self._faiss_index = None
        self._sk_nn = None

    def attach_embeddings(self, embeddings: np.ndarray) -> None:
        self._emb = _l2_normalize_rows(embeddings)
        self._faiss_index = None
        self._sk_nn = None

    def fit(self, embeddings: np.ndarray) -> None:
        self.attach_embeddings(embeddings)
        self._build_search_backend()

    def rebuild_search_backend(self) -> None:
        """Rebuild FAISS or sklearn index from attached embeddings."""
        self._build_search_backend()

    def _build_search_backend(self) -> None:
        if self._emb is None:
            raise RuntimeError("No embeddings attached")
        n, dim = self._emb.shape
        self._backend_effective = self._backend_requested
        self._faiss_index = None
        self._sk_nn = None
        if self._backend_effective == "faiss":
            try:
                import faiss

                idx = faiss.IndexFlatIP(dim)
                idx.add(self._emb)
                self._faiss_index = idx
                logger.info("FAISS IndexFlatIP built: n=%d dim=%d", n, dim)
            except Exception as e:
                logger.warning("FAISS failed (%s); using sklearn NearestNeighbors.", e)
                self._backend_effective = "sklearn"
        if self._backend_effective == "sklearn":
            from sklearn.neighbors import NearestNeighbors

            self._sk_nn = NearestNeighbors(metric="cosine", algorithm="brute")
            self._sk_nn.fit(self._emb)

    def _cache_context(self) -> bytes:
        if self._emb is None:
            raise RuntimeError("Attach corpus embeddings before using the index cache")
        return b"similarity-faiss-v1" + hashlib.sha256(self._emb.tobytes()).digest()

    def save_faiss(self, path: Path) -> None:
        if self._faiss_index is None:
            return
        import faiss

        save_encrypted(path, faiss.serialize_index(self._faiss_index).tobytes(), self._cache_context())
        logger.info("Saved FAISS index to %s", path)

    def try_load_faiss(self, path: Path) -> bool:
        if not path.is_file():
            return False
        try:
            import faiss

            data = load_encrypted(path, self._cache_context())
            self._faiss_index = faiss.deserialize_index(np.frombuffer(data, dtype=np.uint8))
            self._backend_effective = "faiss"
            self._sk_nn = None
            logger.info("Loaded FAISS index from %s", path)
            return True
        except Exception as e:
            logger.warning("Could not load FAISS index (%s): %s", path, e)
            return False

    def search(self, query_vectors: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
        if self._emb is None:
            raise RuntimeError("Index not fitted")
        q = _l2_normalize_rows(query_vectors)
        n_docs = self._emb.shape[0]
        k = max(1, min(int(top_k), n_docs))

        if self._faiss_index is not None:
            sims, idx = self._faiss_index.search(q, k)
            return idx, sims

        if self._sk_nn is None:
            from sklearn.neighbors import NearestNeighbors

            self._sk_nn = NearestNeighbors(metric="cosine", algorithm="brute")
            self._sk_nn.fit(self._emb)

        dist, idx = self._sk_nn.kneighbors(q, n_neighbors=k, return_distance=True)
        sim = 1.0 - dist
        return idx, sim

    @property
    def embeddings(self) -> np.ndarray:
        if self._emb is None:
            raise RuntimeError("Index not fitted")
        return self._emb
