from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class DocumentMetadata:
    """Non-sensitive catalog fields only — never raw document body."""

    source_path: str
    byte_length: int
    token_count: int
    task: Optional[str] = None
    category: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IngestedDocument:
    """In-memory bundle during ingest; raw text must not be persisted."""

    document_id: str
    doc_sha256: str
    metadata: DocumentMetadata
    # Ephemeral — cleared before persistence
    raw_text: Optional[str] = None
    # Privacy-safe structural channel (hashed token ids)
    structural_token_ids: Optional[List[int]] = None
    embedding: Optional[Any] = None  # np.ndarray set after encoding
    simhash: int = 0
    minhash: Optional[List[int]] = None
    bloom_bits_hex: Optional[str] = None
