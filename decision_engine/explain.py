from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Literal, Tuple

RiskLevel = Literal["low", "medium", "high"]


@dataclass(frozen=True)
class DecisionResult:
    similarity_score: float
    risk_level: RiskLevel
    semantic_overlap_pct: float
    structural_overlap_pct: float
    weights_semantic: float
    weights_structural: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "similarity_score": self.similarity_score,
            "risk_level": self.risk_level,
            "explanation": {
                "semantic_overlap_pct": self.semantic_overlap_pct,
                "structural_overlap_pct": self.structural_overlap_pct,
                "weights": {
                    "semantic": self.weights_semantic,
                    "structural": self.weights_structural,
                },
            },
        }


class DecisionEngine:
    """Map hybrid score to risk tiers; surface interpretable breakdown."""

    def __init__(self, config: Dict[str, Any]) -> None:
        d = config["decision_engine"]["risk_thresholds"]
        self.low_max = float(d["low_max"])
        self.medium_max = float(d["medium_max"])
        w_sem = float(config["similarity_engine"]["weight_semantic"])
        w_str = float(config["similarity_engine"]["weight_structural"])
        t = w_sem + w_str
        self.w_sem = w_sem / t if t > 0 else 0.5
        self.w_str = w_str / t if t > 0 else 0.5

    def classify(self, hybrid_score: float, sem01: float, struct01: float) -> DecisionResult:
        if hybrid_score <= self.low_max:
            risk: RiskLevel = "low"
        elif hybrid_score <= self.medium_max:
            risk = "medium"
        else:
            risk = "high"
        return DecisionResult(
            similarity_score=float(hybrid_score),
            risk_level=risk,
            semantic_overlap_pct=round(100.0 * float(sem01), 4),
            structural_overlap_pct=round(100.0 * float(struct01), 4),
            weights_semantic=self.w_sem,
            weights_structural=self.w_str,
        )
