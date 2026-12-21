#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import random
import uuid
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

from decision_engine.explain import DecisionEngine
from evaluation.runner import EvaluationRunner
from features.semantic import SemanticEncoder
from ingestion.ingest import (
    MAX_FILE_BYTES, CorpusIngester, load_corpus_store, normalized_tokens, persist_corpus, read_bounded,
)
from privacy.representations import structural_ids
from privacy.store import store_cipher
from retrieval.vector_index import VectorIndex
from similarity_engine.hybrid import HybridSimilarityEngine

REPO_ROOT = Path(__file__).resolve().parent


def load_config(config_path: Path) -> Dict[str, Any]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    paths = raw.setdefault("paths", {})
    paths["repo_root"] = str(REPO_ROOT)
    paths.setdefault("outputs_dir", "outputs")
    paths.setdefault("store_dir", "outputs/store")
    paths.setdefault("corpus_dir", "data")
    return raw


def setup_logging(cfg: Dict[str, Any]) -> None:
    log_cfg = cfg.get("logging", {})
    level = getattr(logging, str(log_cfg.get("level", "INFO")).upper(), logging.INFO)
    fmt = str(
        log_cfg.get("format", "%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    logging.basicConfig(level=level, format=fmt)


def set_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def cmd_ingest(cfg: Dict[str, Any]) -> None:
    store_cipher()  # Fail before loading a model if no private storage key is available.
    store = REPO_ROOT / cfg["paths"]["store_dir"]
    ingester = CorpusIngester(cfg)
    docs = ingester.ingest_corpus_dir()
    if not docs:
        raise SystemExit("No documents ingested — check corpus_dir and text_glob.")
    persist_corpus(docs, store)


def cmd_build_index(cfg: Dict[str, Any]) -> None:
    store = REPO_ROOT / cfg["paths"]["store_dir"]
    emb, _, _, _ = load_corpus_store(store)
    index = VectorIndex(cfg)
    index.fit(emb)
    index.save_faiss(store / "faiss.enc")


def cmd_evaluate(cfg: Dict[str, Any]) -> None:
    store = REPO_ROOT / cfg["paths"]["store_dir"]
    out_dir = REPO_ROOT / cfg["paths"]["outputs_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    emb, meta, struct, lengths = load_corpus_store(store)
    runner = EvaluationRunner(cfg)
    report = runner.run(emb, struct, lengths, meta)
    (out_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    write_config_snapshot(cfg)
    logging.getLogger(__name__).info("Wrote %s", out_dir / "evaluation.json")


def cmd_query(cfg: Dict[str, Any], query_file: Path, top_k: int) -> None:
    store = REPO_ROOT / cfg["paths"]["store_dir"]
    emb, meta, struct, lengths = load_corpus_store(store)
    tokens = normalized_tokens(read_bounded(query_file, MAX_FILE_BYTES), cfg["ingestion"])
    query_id = str(uuid.uuid4())
    max_tok = int(cfg["structural"]["lcs_max_tokens"])
    q_struct = structural_ids(tokens, max_tokens=max_tok)
    encoder = SemanticEncoder(cfg)
    q_emb = encoder.encode_single(" ".join(tokens)).reshape(1, -1)

    index = VectorIndex(cfg)
    index.attach_embeddings(emb)
    if not index.try_load_faiss(store / "faiss.enc"):
        index.rebuild_search_backend()

    idx, _sims = index.search(q_emb, top_k)
    idx_row = idx[0]

    hybrid_engine = HybridSimilarityEngine(cfg)
    decider = DecisionEngine(cfg)

    rows: List[Dict[str, Any]] = []
    for rank, j in enumerate(idx_row.tolist(), start=1):
        j = int(j)
        doc_slice = struct[j, : int(lengths[j])] if int(lengths[j]) > 0 else struct[j, :0]
        sem01, st, hy = hybrid_engine.score_pair(q_emb[0], emb[j], q_struct, doc_slice.tolist())
        decision = decider.classify(hy, sem01, st)
        rows.append(
            {
                "query_id": query_id,
                "rank": rank,
                "candidate_document_id": meta[j]["document_id"],
                "semantic_overlap_pct": decision.semantic_overlap_pct,
                "structural_overlap_pct": decision.structural_overlap_pct,
                "hybrid_score_0_1": round(hy, 6),
                "risk_level": decision.risk_level,
            }
        )

    out_dir = REPO_ROOT / cfg["paths"]["outputs_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "similarity_results.csv", index=False)
    logging.getLogger(__name__).info("Wrote %s", out_dir / "similarity_results.csv")


def write_config_snapshot(cfg: Dict[str, Any]) -> None:
    out_dir = REPO_ROOT / cfg["paths"]["outputs_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    snap = json.loads(json.dumps(cfg, default=str))
    snap["paths"]["repo_root"] = "."
    (out_dir / "system_config_snapshot.json").write_text(
        json.dumps(snap, indent=2, sort_keys=True), encoding="utf-8"
    )


def cmd_pipeline(cfg: Dict[str, Any], query_file: Path | None, top_k: int) -> None:
    cmd_ingest(cfg)
    cmd_build_index(cfg)
    cmd_evaluate(cfg)
    write_config_snapshot(cfg)
    if query_file is not None:
        cmd_query(cfg, query_file, top_k)


def main() -> None:
    parser = argparse.ArgumentParser(description="Privacy-Preserving Document Similarity Engine")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "default.yaml",
        help="Path to YAML configuration",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="Ingest corpus into privacy-safe store")

    sub.add_parser("build-index", help="Build FAISS/sklearn vector index")

    sub.add_parser("evaluate", help="Run pairwise evaluation (uses store only)")

    p_q = sub.add_parser("query", help="Query top-K similar documents (query text not persisted)")
    p_q.add_argument("--query-file", type=Path, required=True)
    p_q.add_argument("--top-k", type=int, default=None)

    p_all = sub.add_parser("pipeline", help="ingest → index → evaluate → config snapshot [optional query]")
    p_all.add_argument("--query-file", type=Path, default=None)
    p_all.add_argument("--top-k", type=int, default=None)

    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_logging(cfg)
    set_determinism(int(cfg.get("project", {}).get("seed", 42)))
    top_default = int(cfg["retrieval"]["top_k_default"])

    if args.command == "ingest":
        cmd_ingest(cfg)
    elif args.command == "build-index":
        cmd_build_index(cfg)
    elif args.command == "evaluate":
        cmd_evaluate(cfg)
    elif args.command == "query":
        cmd_query(cfg, args.query_file, args.top_k or top_default)
    elif args.command == "pipeline":
        cmd_pipeline(cfg, args.query_file, args.top_k or top_default)
    else:
        parser.error("Unknown command")


if __name__ == "__main__":
    main()
