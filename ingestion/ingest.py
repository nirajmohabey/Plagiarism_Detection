from __future__ import annotations

import csv
from io import BytesIO, StringIO
import json
import logging
import os
from pathlib import Path
import stat
from typing import Any, Iterable
import uuid

import numpy as np

from features.semantic import SemanticEncoder
from ingestion.schema import DocumentMetadata, IngestedDocument
from privacy.representations import structural_ids
from privacy.store import load_encrypted, save_encrypted

logger = logging.getLogger(__name__)
MAX_DOCUMENTS = 1024
MAX_FILE_BYTES = 256 * 1024
MAX_CORPUS_BYTES = 16 * 1024 * 1024
MAX_CHARACTERS = 65536
MAX_TOKENS = 8192
STORE_PURPOSE = b"similarity-corpus-v1"


def read_bounded(path: Path, remaining: int) -> bytes:
    """Read only the regular file that was checked. Windows lacks O_NOFOLLOW."""
    limit = min(remaining, MAX_FILE_BYTES)
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError("Expected a regular input file")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode) or not os.path.samestat(info, opened):
            raise ValueError("Input changed during admission")
        if opened.st_size > limit:
            raise ValueError("Input exceeds the file or corpus byte limit")
        data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("Input exceeds the file or corpus byte limit")
        return data


def normalized_tokens(data: bytes, settings: dict[str, Any]) -> list[str]:
    text = data.decode(settings.get("encoding", "utf-8"), errors=settings.get("errors", "ignore"))
    tokens = text.lower().split(None, MAX_TOKENS)
    if len(tokens) > MAX_TOKENS or sum(map(len, tokens)) + len(tokens) - 1 > MAX_CHARACTERS:
        raise ValueError("Input exceeds the character or token limit")
    return tokens


class CorpusIngester:
    """Validate the complete bounded corpus before invoking the encoder."""

    def __init__(self, config: dict[str, Any]) -> None:
        paths = config["paths"]
        self._repo_root = Path(paths["repo_root"]).resolve()
        self._corpus_dir = (self._repo_root / paths["corpus_dir"]).resolve()
        self._ing_cfg = config["ingestion"]
        self._max_tokens = int(config["structural"]["lcs_max_tokens"])
        self._encoder = SemanticEncoder(config)

    def discover_files(self) -> list[Path]:
        files = []
        for path in self._corpus_dir.glob(self._ing_cfg["text_glob"]):
            if len(files) >= MAX_DOCUMENTS:
                raise ValueError("Too many corpus documents")
            files.append(path)
        return sorted(files)

    def _load_sidecar_metadata(self) -> dict[str, dict[str, str]]:
        rel = self._ing_cfg.get("file_information_csv")
        if not rel:
            return {}
        csv_path = self._repo_root / rel
        if not csv_path.exists():
            logger.warning("Metadata sidecar was not found")
            return {}
        rows = csv.DictReader(StringIO(read_bounded(csv_path, MAX_FILE_BYTES).decode("utf-8-sig")))
        result = {}
        for i, row in enumerate(rows):
            if i >= MAX_DOCUMENTS:
                raise ValueError("Too many metadata records")
            result[row["File"]] = row
        return result

    def ingest_paths(self, paths: Iterable[Path]) -> list[IngestedDocument]:
        sidecar = self._load_sidecar_metadata()
        documents = []
        remaining = MAX_CORPUS_BYTES
        for path in paths:
            if len(documents) >= MAX_DOCUMENTS:
                raise ValueError("Too many corpus documents")
            data = read_bounded(path, remaining)
            remaining -= len(data)
            tokens = normalized_tokens(data, self._ing_cfg)
            normalized = " ".join(tokens)
            sc = sidecar.get(path.name, {})
            resolved = path.resolve()
            relative = resolved.relative_to(self._repo_root) if resolved.is_relative_to(self._repo_root) else path.name
            documents.append(IngestedDocument(
                document_id=str(uuid.uuid4()),
                metadata=DocumentMetadata(
                    source_path=str(relative),
                    byte_length=len(normalized.encode("utf-8")),
                    token_count=len(tokens),
                    task=sc.get("Task") or None,
                    category=sc.get("Category") or None,
                ),
                raw_text=normalized,
                structural_token_ids=structural_ids(tokens, self._max_tokens),
            ))
        for start in range(0, len(documents), 32):
            batch = documents[start:start + 32]
            embeddings = self._encoder.encode_batch([doc.raw_text or "" for doc in batch])
            for doc, embedding in zip(batch, embeddings, strict=True):
                doc.embedding = embedding
                doc.raw_text = None
        return documents

    def ingest_corpus_dir(self) -> list[IngestedDocument]:
        return self.ingest_paths(self.discover_files())


def persist_corpus(documents: list[IngestedDocument], store_dir: Path):
    """Store the metadata, embeddings and ordered identifiers as a single sealed snapshot."""
    if not documents:
        raise ValueError("persist_corpus: empty document list")
    embeddings = np.vstack([doc.embedding for doc in documents]).astype(np.float32)
    lengths = np.array([len(doc.structural_token_ids or []) for doc in documents], dtype=np.int32)
    structural = np.zeros((len(documents), lengths.max()), dtype=np.uint64)
    metadata = []
    for i, doc in enumerate(documents):
        structural[i, :lengths[i]] = doc.structural_token_ids or []
        m = doc.metadata
        metadata.append({
            "document_id": doc.document_id,
            "metadata": {"source_path": m.source_path, "byte_length": m.byte_length,
                         "token_count": m.token_count, "task": m.task, "category": m.category},
        })
    blob = BytesIO()
    np.savez(blob, embeddings=embeddings, structural=structural, lengths=lengths, metadata=json.dumps(metadata))
    save_encrypted(store_dir / "corpus.enc", blob.getvalue(), STORE_PURPOSE)
    return embeddings, metadata, structural, lengths


def load_corpus_store(store_dir: Path):
    data = load_encrypted(store_dir / "corpus.enc", STORE_PURPOSE)
    with np.load(BytesIO(data), allow_pickle=False) as snapshot:
        return (snapshot["embeddings"], json.loads(snapshot["metadata"].item()),
                snapshot["structural"], snapshot["lengths"])
