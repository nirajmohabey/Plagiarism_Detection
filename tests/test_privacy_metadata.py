import json
from pathlib import Path

import numpy as np

from ingestion.ingest import persist_corpus
from ingestion.schema import DocumentMetadata, IngestedDocument


def test_persisted_metadata_has_no_raw_text(tmp_path):
    store = tmp_path / "store"
    meta = DocumentMetadata(
        source_path="data/sample.txt",
        byte_length=12,
        token_count=2,
        task="a",
        category="non",
    )
    doc = IngestedDocument(
        document_id="11111111-1111-5111-8111-111111111111",
        doc_sha256="0" * 64,
        metadata=meta,
        structural_token_ids=[101, 202, 303],
        simhash=42,
        minhash=[1, 2, 3],
        bloom_bits_hex="abcd",
    )
    doc.embedding = np.linspace(0.1, 0.8, num=8, dtype=np.float32)
    persist_corpus([doc], store)

    text = (store / "metadata.jsonl").read_text(encoding="utf-8")
    for line in text.strip().splitlines():
        obj = json.loads(line)
        assert "raw_text" not in obj
        assert "text" not in obj
        assert "document_id" in obj
