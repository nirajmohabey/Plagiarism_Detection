from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np

logger = logging.getLogger(__name__)


class SemanticEncoder:
    """Sentence embeddings via sentence-transformers (MiniLM family by default)."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self._cfg = config["semantic"]
        self._batch = int(config.get("performance", {}).get("batch_size", self._cfg.get("batch_size", 32)))
        if not 1 <= self._batch <= 64:
            raise ValueError("batch_size must be between 1 and 64")
        self._model_name = str(self._cfg["model_name"])
        self._normalize = bool(self._cfg.get("normalize_embeddings", True))
        self._model = None

    def _lazy_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading sentence-transformers model: %s", self._model_name)
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def encode_batch(self, texts: List[str]) -> np.ndarray:
        model = self._lazy_model()
        emb = model.encode(
            [text[:8192] for text in texts],
            batch_size=self._batch,
            convert_to_numpy=True,
            normalize_embeddings=self._normalize,
            show_progress_bar=False,
        )
        return np.asarray(emb, dtype=np.float32)

    def encode_single(self, text: str) -> np.ndarray:
        return self.encode_batch([text])[0]
