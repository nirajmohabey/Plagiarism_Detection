import csv
from pathlib import Path
import secrets
import uuid

from cryptography.exceptions import InvalidTag
import numpy as np
import pytest

from features.semantic import SemanticEncoder
from ingestion import ingest
from retrieval.vector_index import VectorIndex
from run import cmd_build_index, cmd_ingest, cmd_query, load_config


@pytest.fixture
def config(tmp_path, monkeypatch):
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/default.yaml")
    cfg["paths"].update(repo_root=str(tmp_path), corpus_dir=str(tmp_path),
                        store_dir=str(tmp_path / "store"), outputs_dir=str(tmp_path))
    cfg["ingestion"]["file_information_csv"] = None
    monkeypatch.setenv("SIMILARITY_STORE_KEY", secrets.token_hex(32))
    return cfg


def test_sealed_corpus_and_random_query_ids(config, monkeypatch, tmp_path):
    monkeypatch.setattr(SemanticEncoder, "encode_batch",
                        lambda self, texts: np.ones((len(texts), 4), dtype=np.float32))
    path = tmp_path / "sample.txt"
    path.write_text("Example document", encoding="utf-8")
    cmd_ingest(config)
    store = tmp_path / "store"
    assert [p.name for p in store.iterdir()] == ["corpus.enc"]
    emb, meta, struct, lengths = ingest.load_corpus_store(store)
    assert set(meta[0]) == {"document_id", "metadata"}
    assert uuid.UUID(meta[0]["document_id"]).version == 4
    assert struct.shape == (1, 2) and lengths.tolist() == [2]
    assert emb.shape == (1, 4)
    cmd_build_index(config)
    if (store / "faiss.enc").exists():
        index = VectorIndex(config)
        index.attach_embeddings(emb)
        assert index.try_load_faiss(store / "faiss.enc")
    reports = []
    for _ in range(2):
        cmd_query(config, path, 1)
        with (tmp_path / "similarity_results.csv").open(encoding="utf-8") as stream:
            row = next(csv.DictReader(stream))
            assert "query_sha256" not in row and "candidate_source_path" not in row
            assert row["candidate_document_id"] == meta[0]["document_id"]
            assert float(row["hybrid_score_0_1"]) == pytest.approx(1.0)
            reports.append(row["query_id"])
    assert reports[0] != reports[1]
    cmd_ingest(config)
    assert ingest.load_corpus_store(store)[1][0]["document_id"] != meta[0]["document_id"]
    monkeypatch.setenv("SIMILARITY_STORE_KEY", secrets.token_hex(32))
    with pytest.raises(InvalidTag):
        ingest.load_corpus_store(store)
    monkeypatch.delenv("SIMILARITY_STORE_KEY")
    with pytest.raises(ValueError, match="SIMILARITY_STORE_KEY"):
        cmd_ingest(config)


@pytest.mark.parametrize(("attribute", "limit"), [
    ("MAX_DOCUMENTS", 1), ("MAX_FILE_BYTES", 4), ("MAX_CORPUS_BYTES", 9),
    ("MAX_TOKENS", 1), ("MAX_CHARACTERS", 4)
])
def test_corpus_admission_precedes_model_work(config, monkeypatch, tmp_path, attribute, limit):
    monkeypatch.setattr(ingest, attribute, limit)
    monkeypatch.setattr(SemanticEncoder, "encode_batch", lambda *_: pytest.fail("Unexpected encoding"))
    for name in ["a.txt", "b.txt"]:
        (tmp_path / name).write_bytes(b"ab cd")
    with pytest.raises(ValueError):
        cmd_ingest(config)
    assert not (tmp_path / "store").exists()


def test_regular_file_and_query_bounds(tmp_path):
    with pytest.raises(ValueError, match="regular input"):
        ingest.read_bounded(tmp_path, 100)
    path = tmp_path / "query.txt"
    path.write_bytes(b"test")
    assert ingest.read_bounded(path, 4) == b"test"
    with pytest.raises(ValueError, match="byte limit"):
        ingest.read_bounded(path, 3)
