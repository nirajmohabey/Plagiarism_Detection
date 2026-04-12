from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def binary_metrics_at_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    y_pred = (scores >= threshold).astype(np.int32)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / max(1, len(y_true))
    return {
        "threshold": float(threshold),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "accuracy": float(acc),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def sweep_thresholds(
    y_true: np.ndarray, scores: np.ndarray, grid: np.ndarray
) -> List[Dict[str, float]]:
    rows = []
    for t in grid:
        rows.append(binary_metrics_at_threshold(y_true, scores, float(t)))
    return rows


def pick_best_f1(rows: List[Dict[str, float]]) -> Dict[str, float]:
    return max(rows, key=lambda r: r["f1"])
