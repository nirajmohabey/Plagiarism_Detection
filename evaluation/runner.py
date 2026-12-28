from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Set, Tuple

import numpy as np
from joblib import Parallel, delayed

from features.lcs import normalized_lcs_score
from similarity_engine.hybrid import HybridSimilarityEngine
from evaluation.metrics import binary_metrics_at_threshold, pick_best_f1, sweep_thresholds

logger = logging.getLogger(__name__)


class Pair(NamedTuple):
    answer: int
    source: int
    label: int
    kind: str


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

    def _build_pairs(self, meta: List[Dict[str, Any]]) -> List[Pair]:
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

        same_task: List[Tuple[int, int]] = []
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
            # An original answer compared with its own source is the hard negative:
            # both cover one topic, so topic overlap alone must not look like copying.
            for ot in tasks:
                orig = _orig_name_for_task(ot)
                j = name_to_i.get(orig)
                if j is None:
                    continue
                npair = (i, j)
                if npair not in seen_n:
                    seen_n.add(npair)
                    (same_task if ot == str(task).lower() else negatives).append(npair)

        seed = int(self._eval_cfg.get("pair_seed", 42))
        rng = np.random.RandomState(seed)
        max_p = int(self._eval_cfg.get("max_positive_pairs", 200))
        max_n = int(self._eval_cfg.get("max_negative_pairs", 200))
        if len(positives) > max_p:
            idx = rng.choice(len(positives), size=max_p, replace=False)
            positives = [positives[int(k)] for k in idx]
        # The cap trims easy cross-task negatives first.
        if len(same_task) > max_n:
            idx = rng.choice(len(same_task), size=max_n, replace=False)
            same_task = [same_task[int(k)] for k in idx]
        max_cross = max_n - len(same_task)
        if len(negatives) > max_cross:
            idx = rng.choice(len(negatives), size=max_cross, replace=False)
            negatives = [negatives[int(k)] for k in idx]

        pairs = [Pair(a, b, 1, "same_task") for a, b in positives]
        pairs += [Pair(a, b, 0, "same_task") for a, b in same_task]
        pairs += [Pair(a, b, 0, "cross_task") for a, b in negatives]
        pairs.sort()
        logger.info(
            "Built %d pairs (%d pos, %d same-task neg, %d cross-task neg)",
            len(pairs), len(positives), len(same_task), len(negatives),
        )
        return pairs

    def _validation_mask(self, pairs: List[Pair]) -> np.ndarray:
        """Split submitted answers, not pairs, so every pair of an answer shares a side."""
        val_frac = float(self._eval_cfg.get("val_fraction", 0.25))
        label = {}
        for p in pairs:
            label[p.answer] = max(label.get(p.answer, 0), p.label)
        rng = np.random.RandomState(int(self._eval_cfg.get("pair_seed", 42)))
        held_out: Set[int] = set()
        for value in (0, 1):
            answers = sorted(a for a, y in label.items() if y == value)
            if len(answers) < 2:
                raise ValueError("Evaluation needs at least two submitted answers in each class.")
            n_val = min(len(answers) - 1, max(1, int(round(len(answers) * val_frac))))
            held_out.update(int(a) for a in rng.permutation(answers)[:n_val])
        return np.array([p.answer in held_out for p in pairs], dtype=bool)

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

    def _score_pairs(
        self,
        pairs: List[Pair],
        emb: np.ndarray,
        struct: np.ndarray,
        lengths: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """Score each pair once and return every method's column."""
        def one(p: Pair) -> Tuple[float, float, float]:
            return self._score_pair_tensors(p.answer, p.source, emb, struct, lengths)

        if self._n_jobs == 1 or len(pairs) < 16:
            rows = [one(p) for p in pairs]
        else:
            # Keep decrypted arrays in this process, away from disk-backed worker transfers.
            rows = Parallel(n_jobs=self._n_jobs, require="sharedmem")(delayed(one)(p) for p in pairs)
        table = np.asarray(rows, dtype=np.float64)
        return {"semantic_only": table[:, 0], "lcs_only": table[:, 1], "hybrid": table[:, 2]}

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
        methods = list(self._eval_cfg.get("methods", ["lcs_only", "semantic_only", "hybrid"]))
        unknown = set(methods) - {"lcs_only", "semantic_only", "hybrid"}
        if unknown:
            raise ValueError(f"Unknown evaluation methods: {sorted(unknown)}")

        y = np.array([p.label for p in pairs], dtype=np.int32)
        same_task = np.array([p.kind == "same_task" for p in pairs], dtype=bool)
        val_mask = self._validation_mask(pairs)
        train_mask = ~val_mask
        steps = int(self._eval_cfg.get("threshold_grid_steps", 31))
        grid = np.linspace(0.0, 1.0, steps)
        scores_by_method = self._score_pairs(pairs, emb, struct, lengths)

        def count(mask: np.ndarray) -> Dict[str, int]:
            return {
                "submitted_answers": len({p.answer for p, m in zip(pairs, mask) if m}),
                "positive_pairs": int((mask & (y == 1)).sum()),
                "same_task_negative_pairs": int((mask & same_task & (y == 0)).sum()),
                "cross_task_negative_pairs": int((mask & ~same_task).sum()),
            }

        out: Dict[str, Any] = {
            "pairs_total": len(pairs),
            "val_fraction": float(self._eval_cfg.get("val_fraction", 0.25)),
            "split": {
                "unit": "submitted_answer",
                "train": count(train_mask),
                "validation": count(val_mask),
                "note": "Submitted answers are disjoint. The five source articles appear on both sides.",
            },
            "methods": {},
        }
        for method in methods:
            scores = scores_by_method[method]
            sweep_tr = sweep_thresholds(y[train_mask], scores[train_mask], grid)
            thr = pick_best_f1(sweep_tr)["threshold"]
            hard = val_mask & same_task
            out["methods"][method] = {
                "best_threshold_train": thr,
                "train_sweep": sweep_tr,
                "validation": binary_metrics_at_threshold(y[val_mask], scores[val_mask], thr),
                "validation_same_task_only": binary_metrics_at_threshold(y[hard], scores[hard], thr),
            }
        return out
