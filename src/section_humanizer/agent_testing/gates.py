"""Pass/fail gates and aggregate metrics for agent testing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence


@dataclass
class GateConfig:
    """Regression gates applied to suite / run summaries."""

    target_ai_score: float = 0.28
    min_mean_cosine: float = 0.85
    min_score_delta: float = 0.05
    max_failure_rate: float = 0.0  # fraction of docs allowed to miss target
    require_improvement: bool = True


@dataclass
class GateResult:
    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)
    messages: List[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": self.checks,
            "messages": self.messages,
        }


def evaluate_document_gates(
    *,
    initial_ai: float,
    final_ai: float,
    mean_cosine: Optional[float],
    target_ai_score: float,
    min_cosine: float,
    require_improvement: bool = True,
) -> GateResult:
    checks = {
        "reached_target_ai": final_ai <= target_ai_score,
        "meaning_ok": mean_cosine is None or mean_cosine >= min_cosine,
        "improved": (initial_ai - final_ai) >= 0.0 if require_improvement else True,
    }
    messages: List[str] = []
    if not checks["reached_target_ai"]:
        messages.append(
            f"final AI score {final_ai:.3f} exceeds target {target_ai_score:.3f}"
        )
    if not checks["meaning_ok"]:
        messages.append(
            f"mean cosine {mean_cosine:.3f} below minimum {min_cosine:.3f}"
        )
    if not checks["improved"]:
        messages.append("AI score did not improve versus baseline")
    # Document passes only if target + meaning; improvement is reported but soft by default
    # for already-low baselines. Hard fail only on target+meaning when require_improvement.
    passed = checks["reached_target_ai"] and checks["meaning_ok"]
    if require_improvement and initial_ai > target_ai_score:
        passed = passed and checks["improved"]
    return GateResult(passed=passed, checks=checks, messages=messages)


def evaluate_suite_gates(
    doc_results: Sequence[dict[str, Any]],
    gate: GateConfig,
) -> GateResult:
    if not doc_results:
        return GateResult(passed=False, messages=["no documents in suite"])

    failures = [d for d in doc_results if not d.get("passed", False)]
    failure_rate = len(failures) / len(doc_results)
    mean_final = sum(d["final_ai_score"] for d in doc_results) / len(doc_results)
    mean_initial = sum(d["initial_ai_score"] for d in doc_results) / len(doc_results)
    cosines = [d["mean_cosine"] for d in doc_results if d.get("mean_cosine") is not None]
    mean_cos = sum(cosines) / len(cosines) if cosines else None
    delta = mean_initial - mean_final

    checks = {
        "failure_rate_ok": failure_rate <= gate.max_failure_rate,
        "mean_ai_ok": mean_final <= gate.target_ai_score,
        "cosine_ok": mean_cos is None or mean_cos >= gate.min_mean_cosine,
        "delta_ok": delta >= gate.min_score_delta,
    }
    messages: List[str] = []
    if not checks["failure_rate_ok"]:
        messages.append(
            f"failure rate {failure_rate:.2%} exceeds max {gate.max_failure_rate:.2%}"
        )
    if not checks["mean_ai_ok"]:
        messages.append(
            f"suite mean final AI {mean_final:.3f} exceeds target {gate.target_ai_score:.3f}"
        )
    if not checks["cosine_ok"] and mean_cos is not None:
        messages.append(
            f"suite mean cosine {mean_cos:.3f} below {gate.min_mean_cosine:.3f}"
        )
    if not checks["delta_ok"]:
        messages.append(
            f"suite AI delta {delta:.3f} below minimum {gate.min_score_delta:.3f}"
        )

    passed = all(checks.values())
    return GateResult(passed=passed, checks=checks, messages=messages)


def weighted_mean(values: Sequence[float], weights: Sequence[float]) -> float:
    if not values:
        return 0.0
    wsum = sum(weights) or 1.0
    return sum(v * w for v, w in zip(values, weights)) / wsum
