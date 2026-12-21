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
    metadata: DocumentMetadata
    # Ephemeral — cleared before persistence
    raw_text: Optional[str] = None
    # Sensitive ordered sequence, encrypted together with the embeddings.
    structural_token_ids: Optional[List[int]] = None
    embedding: Optional[Any] = None  # np.ndarray set after encoding
