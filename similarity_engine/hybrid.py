from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np

from features.lcs import normalized_lcs_score


class HybridSimilarityEngine:
    """final = w_sem * semantic + w_str * structural (config-driven, renormalized weights)."""

    def __init__(self, config: Dict[str, Any]) -> None:
        s = config["similarity_engine"]
        w_sem = float(s["weight_semantic"])
        w_str = float(s["weight_structural"])
        total = w_sem + w_str
        if total <= 0:
            raise ValueError("Similarity weights must sum to a positive value.")
        self.w_sem = w_sem / total
        self.w_str = w_str / total
        self._lcs_mode = str(config["structural"].get("normalize", "max_length"))

    def semantic_cosine_from_embeddings(
        self, a: np.ndarray, b: np.ndarray
    ) -> float:
        """Assumes L2-normalized embedding vectors."""
        a = np.asarray(a, dtype=np.float32).ravel()
        b = np.asarray(b, dtype=np.float32).ravel()
        return float(np.clip(np.dot(a, b), -1.0, 1.0))

    def structural_score(
        self, seq_a: Sequence[int], seq_b: Sequence[int]
    ) -> float:
        la = [int(x) for x in seq_a]
        lb = [int(x) for x in seq_b]
        return normalized_lcs_score(la, lb, mode=self._lcs_mode)

    def hybrid(
        self, sem: float, struct: float
    ) -> float:
        h = self.w_sem * float(sem) + self.w_str * float(struct)
        return float(np.clip(h, 0.0, 1.0))

    def score_pair(
        self,
        emb_query: np.ndarray,
        emb_doc: np.ndarray,
        struct_query: Sequence[int],
        struct_doc: Sequence[int],
    ) -> Tuple[float, float, float]:
        sem = self.semantic_cosine_from_embeddings(emb_query, emb_doc)
        # Map cosine [-1,1] -> [0,1] for comparable hybrid scale with LCS in [0,1]
        sem01 = (sem + 1.0) / 2.0
        st = self.structural_score(struct_query, struct_doc)
        hy = self.hybrid(sem01, st)
        return sem01, st, hy
