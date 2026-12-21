from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from joblib import Parallel, delayed

from features.lcs import normalized_lcs_score
from similarity_engine.hybrid import HybridSimilarityEngine
from evaluation.metrics import binary_metrics_at_threshold, pick_best_f1, sweep_thresholds

logger = logging.getLogger(__name__)


def _row_to_basename(row: Dict[str, Any]) -> str:
    return Path(row["metadata"]["source_path"]).name


def _orig_name_for_task(task: str) -> str:
    return f"orig_task{str(task).lower()}.txt"


class EvaluationRunner:
    """Pairwise evaluation using only persisted embeddings + structural hashes (no raw text)."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self._cfg = config
        self._hybrid = HybridSimilarityEngine(config)
        self._lcs_mode = str(config["structural"].get("normalize", "max_length"))
        self._eval_cfg = config["evaluation"]
        self._n_jobs = int(config.get("performance", {}).get("n_jobs", -1))

    def _struct_seq(self, struct_row: np.ndarray, length: int) -> List[int]:
        n = int(length)
        if n <= 0:
            return []
        return [int(x) for x in struct_row[:n].tolist()]

    def _build_pairs(self, meta: List[Dict[str, Any]]) -> List[Tuple[int, int, int]]:
        name_to_i: Dict[str, int] = {}
        for i, row in enumerate(meta):
            name_to_basename = _row_to_basename(row)
            name_to_i[name_to_basename] = i

        positives: List[Tuple[int, int]] = []
        seen_p: Set[Tuple[int, int]] = set()
        for row in meta:
            m = row["metadata"]
            cat = (m.get("category") or "").lower()
            task = m.get("task")
            if task is None or cat not in ("cut", "light", "heavy"):
                continue
            fname = _row_to_basename(row)
            orig = _orig_name_for_task(str(task))
            if orig not in name_to_i or fname not in name_to_i:
                continue
            pair = (name_to_i[fname], name_to_i[orig])
            if pair not in seen_p:
                seen_p.add(pair)
                positives.append(pair)

        negatives: List[Tuple[int, int]] = []
        seen_n: Set[Tuple[int, int]] = set()
        tasks = sorted({str(r["metadata"].get("task", "")).lower() for r in meta if r["metadata"].get("task")})
        for row in meta:
            m = row["metadata"]
            if (m.get("category") or "").lower() != "non":
                continue
            task = m.get("task")
            if not task:
                continue
            i = name_to_i.get(_row_to_basename(row))
            if i is None:
                continue
            for ot in tasks:
                if ot == str(task).lower():
                    continue
                orig = _orig_name_for_task(ot)
                j = name_to_i.get(orig)
                if j is None:
                    continue
                npair = (i, j)
                if npair not in seen_n:
                    seen_n.add(npair)
                    negatives.append(npair)

        seed = int(self._eval_cfg.get("pair_seed", 42))
        rng = np.random.RandomState(seed)
        max_p = int(self._eval_cfg.get("max_positive_pairs", 200))
        max_n = int(self._eval_cfg.get("max_negative_pairs", 200))
        if len(positives) > max_p:
            idx = rng.choice(len(positives), size=max_p, replace=False)
            positives = [positives[int(k)] for k in idx]
        if len(negatives) > max_n:
            idx = rng.choice(len(negatives), size=max_n, replace=False)
            negatives = [negatives[int(k)] for k in idx]

        pairs: List[Tuple[int, int, int]] = []
        for a, b in positives:
            pairs.append((a, b, 1))
        for a, b in negatives:
            pairs.append((a, b, 0))
        pairs.sort(key=lambda t: (t[0], t[1], t[2]))
        logger.info("Built %d pairs (%d pos, %d neg)", len(pairs), len(positives), len(negatives))
        return pairs

    def _score_pair_tensors(
        self,
        i: int,
        j: int,
        emb: np.ndarray,
        struct: np.ndarray,
        lengths: np.ndarray,
    ) -> Tuple[float, float, float]:
        ei, ej = emb[i], emb[j]
        sem = float(np.clip(np.dot(ei, ej), -1.0, 1.0))
        sem01 = (sem + 1.0) / 2.0
        sa = self._struct_seq(struct[i], int(lengths[i]))
        sb = self._struct_seq(struct[j], int(lengths[j]))
        st = normalized_lcs_score(sa, sb, mode=self._lcs_mode)
        hy = self._hybrid.hybrid(sem01, st)
        return sem01, st, hy

    def _compute_method_scores(
        self,
        pairs: List[Tuple[int, int, int]],
        emb: np.ndarray,
        struct: np.ndarray,
        lengths: np.ndarray,
        method: str,
    ) -> np.ndarray:
        def one(p: Tuple[int, int, int]) -> float:
            i, j, _ = p
            sem01, st, hy = self._score_pair_tensors(i, j, emb, struct, lengths)
            if method == "lcs_only":
                return st
            if method == "semantic_only":
                return sem01
            if method == "hybrid":
                return hy
            raise ValueError(method)

        if self._n_jobs == 1 or len(pairs) < 16:
            return np.array([one(p) for p in pairs], dtype=np.float64)
        # Keep decrypted arrays in this process, away from disk-backed worker transfers.
        scores = Parallel(n_jobs=self._n_jobs, require="sharedmem")(delayed(one)(p) for p in pairs)
        return np.asarray(scores, dtype=np.float64)

    def run(
        self,
        emb: np.ndarray,
        struct: np.ndarray,
        lengths: np.ndarray,
        meta: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        pairs = self._build_pairs(meta)
        if not pairs:
            return {"error": "no_pairs", "detail": "Insufficient metadata to build evaluation pairs."}
        y = np.array([p[2] for p in pairs], dtype=np.int32)
        val_frac = float(self._eval_cfg.get("val_fraction", 0.25))
        n = len(pairs)
        n_val = max(1, int(round(n * val_frac)))
        # deterministic split: last chunk as val
        order = np.arange(n)
        train_mask = np.ones(n, dtype=bool)
        train_mask[-n_val:] = False
        val_mask = ~train_mask

        steps = int(self._eval_cfg.get("threshold_grid_steps", 31))
        grid = np.linspace(0.0, 1.0, steps)
        methods = list(self._eval_cfg.get("methods", ["lcs_only", "semantic_only", "hybrid"]))

        out: Dict[str, Any] = {"pairs_total": n, "val_fraction": val_frac, "methods": {}}
        for method in methods:
            scores = self._compute_method_scores(pairs, emb, struct, lengths, method)
            y_tr, s_tr = y[train_mask], scores[train_mask]
            sweep_tr = sweep_thresholds(y_tr, s_tr, grid)
            best = pick_best_f1(sweep_tr)
            thr = best["threshold"]
            y_va, s_va = y[val_mask], scores[val_mask]
            val_metrics = binary_metrics_at_threshold(y_va, s_va, thr)
            full_metrics = binary_metrics_at_threshold(y, scores, thr)
            out["methods"][method] = {
                "best_threshold_train": thr,
                "train_sweep": sweep_tr,
                "validation": val_metrics,
                "full_corpus_at_train_threshold": full_metrics,
            }
        return out
