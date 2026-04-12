import numpy as np
import yaml

from similarity_engine.hybrid import HybridSimilarityEngine


def _minimal_cfg():
    return yaml.safe_load(
        """
similarity_engine:
  weight_semantic: 0.6
  weight_structural: 0.4
structural:
  normalize: max_length
"""
    )


def test_hybrid_weights_renormalize():
    cfg = _minimal_cfg()
    cfg["similarity_engine"]["weight_semantic"] = 3
    cfg["similarity_engine"]["weight_structural"] = 7
    h = HybridSimilarityEngine(cfg)
    assert abs(h.w_sem - 0.3) < 1e-9
    assert abs(h.w_str - 0.7) < 1e-9


def test_semantic_cosine_normalized():
    cfg = _minimal_cfg()
    h = HybridSimilarityEngine(cfg)
    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([1.0, 0.0], dtype=np.float32)
    assert abs(h.semantic_cosine_from_embeddings(a, b) - 1.0) < 1e-6
