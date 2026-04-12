from __future__ import annotations

import hashlib
import json
import logging
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from ingestion.schema import DocumentMetadata, IngestedDocument
from privacy.representations import PrivacyRepresentations
from features.semantic import SemanticEncoder

logger = logging.getLogger(__name__)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


class CorpusIngester:
    """Load corpus files, attach metadata, compute privacy transforms and embeddings."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self._cfg = config
        paths = config["paths"]
        self._repo_root = Path(paths["repo_root"]).resolve()
        self._corpus_dir = (self._repo_root / paths["corpus_dir"]).resolve()
        self._store_dir = (self._repo_root / paths["store_dir"]).resolve()
        self._ing_cfg = config["ingestion"]
        self._priv = PrivacyRepresentations(config)
        self._encoder = SemanticEncoder(config)

    def discover_files(self) -> List[Path]:
        pattern = self._ing_cfg["text_glob"]
        files = sorted(self._corpus_dir.glob(pattern))
        return [p for p in files if p.is_file()]

    def _load_sidecar_metadata(self) -> Dict[str, Dict[str, str]]:
        rel = self._ing_cfg.get("file_information_csv")
        if not rel:
            return {}
        csv_path = (self._repo_root / rel).resolve()
        if not csv_path.is_file():
            logger.warning("file_information_csv not found: %s", csv_path)
            return {}
        df = pd.read_csv(csv_path)
        out: Dict[str, Dict[str, str]] = {}
        for _, row in df.iterrows():
            fname = str(row["File"])
            out[fname] = {
                "task": str(row.get("Task", "")),
                "category": str(row.get("Category", "")),
            }
        return out

    def ingest_paths(self, paths: Iterable[Path]) -> List[IngestedDocument]:
        sidecar = self._load_sidecar_metadata()
        encoding = self._ing_cfg.get("encoding", "utf-8")
        errors = self._ing_cfg.get("errors", "ignore")
        max_tok = int(self._cfg["structural"]["lcs_max_tokens"])

        documents: List[IngestedDocument] = []
        for path in paths:
            try:
                rel = str(path.resolve().relative_to(self._repo_root))
            except ValueError:
                rel = str(path.resolve())
            try:
                text = path.read_text(encoding=encoding, errors=errors)
            except OSError as e:
                logger.error("Failed to read %s: %s", path, e)
                continue
            normalized = _normalize_text(text)
            body_bytes = normalized.encode("utf-8")
            doc_sha = _sha256_hex(body_bytes)
            document_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"doc:{doc_sha}"))

            fname = path.name
            sc = sidecar.get(fname, {})
            meta = DocumentMetadata(
                source_path=rel,
                byte_length=len(body_bytes),
                token_count=len(normalized.split()) if normalized else 0,
                task=sc.get("task") or None,
                category=sc.get("category") or None,
            )

            struct_ids = self._priv.structural_token_ids_from_text(normalized, max_tokens=max_tok)
            sketches = self._priv.compute_sketches(normalized)

            doc = IngestedDocument(
                document_id=document_id,
                doc_sha256=doc_sha,
                metadata=meta,
                raw_text=normalized,
                structural_token_ids=struct_ids,
                simhash=sketches.simhash,
                minhash=sketches.minhash,
                bloom_bits_hex=sketches.bloom_hex,
            )
            documents.append(doc)

        if not documents:
            return documents

        texts = [d.raw_text or "" for d in documents]
        emb = self._encoder.encode_batch(texts)
        for i, d in enumerate(documents):
            d.embedding = emb[i]
            d.raw_text = None  # drop raw text before persistence boundary
        return documents

    def ingest_corpus_dir(self) -> List[IngestedDocument]:
        paths = self.discover_files()
        logger.info("Ingesting %d files from %s", len(paths), self._corpus_dir)
        return self.ingest_paths(paths)


def persist_corpus(
    documents: List[IngestedDocument],
    store_dir: Path,
) -> Tuple[np.ndarray, List[Dict[str, Any]], np.ndarray, np.ndarray]:
    """Write embeddings, structural arrays, and metadata JSONL (no raw text)."""
    if not documents:
        raise ValueError("persist_corpus: empty document list")
    store_dir.mkdir(parents=True, exist_ok=True)
    dim = documents[0].embedding.shape[0]  # type: ignore[index]
    n = len(documents)
    emb = np.vstack([d.embedding for d in documents]).astype(np.float32)  # type: ignore[list-item]

    max_tok = max(len(d.structural_token_ids or []) for d in documents)  # type: ignore[type-var]
    struct = np.zeros((n, max_tok), dtype=np.uint64)
    lengths = np.zeros(n, dtype=np.int32)
    for i, d in enumerate(documents):
        seq = d.structural_token_ids or []
        lengths[i] = len(seq)
        if seq:
            struct[i, : len(seq)] = np.asarray(seq, dtype=np.uint64)

    meta_lines: List[Dict[str, Any]] = []
    for i, d in enumerate(documents):
        m = d.metadata
        meta_lines.append(
            {
                "document_id": d.document_id,
                "doc_sha256": d.doc_sha256,
                "simhash": int(d.simhash),
                "minhash": d.minhash,
                "bloom_bits_hex": d.bloom_bits_hex,
                "metadata": {
                    "source_path": m.source_path,
                    "byte_length": m.byte_length,
                    "token_count": m.token_count,
                    "task": m.task,
                    "category": m.category,
                },
            }
        )

    np.save(store_dir / "embeddings.npy", emb)
    np.save(store_dir / "structural_tokens.npy", struct)
    np.save(store_dir / "structural_lengths.npy", lengths)
    with (store_dir / "metadata.jsonl").open("w", encoding="utf-8") as f:
        for row in meta_lines:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    logger.info("Persisted corpus store under %s", store_dir)
    return emb, meta_lines, struct, lengths


def load_corpus_store(store_dir: Path) -> Tuple[np.ndarray, List[Dict[str, Any]], np.ndarray, np.ndarray]:
    emb = np.load(store_dir / "embeddings.npy")
    struct = np.load(store_dir / "structural_tokens.npy")
    lengths = np.load(store_dir / "structural_lengths.npy")
    meta: List[Dict[str, Any]] = []
    with (store_dir / "metadata.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            meta.append(json.loads(line))
    return emb, meta, struct, lengths
