"""Iterative detection-minimization agent.

Each iteration escalates humanization strength with the explicit goal of driving
AI-detection scores down while preserving meaning (cosine / NLI gate).
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, List, Optional, Sequence

from section_humanizer.config import HumanizerConfig, Preset, apply_preset
from section_humanizer.pipeline.humanizer import HumanizeResult, SectionHumanizer
from section_humanizer.agent_testing.gates import evaluate_document_gates

logger = logging.getLogger("section_humanizer.agent")


@dataclass(frozen=True)
class StrategyStep:
    """One escalation step in the minimization ladder."""

    name: str
    preset: str
    intensity: float
    max_attempts: int
    base_candidates: Optional[int] = None
    early_exit_ai_score: Optional[float] = None
    skip_if_ai_below: Optional[float] = None
    target_ai_score: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_STRATEGY_LADDER: tuple[StrategyStep, ...] = (
    StrategyStep("light", "light", 0.30, 3, base_candidates=3, early_exit_ai_score=0.35),
    StrategyStep("standard", "standard", 0.50, 5, base_candidates=5, early_exit_ai_score=0.25),
    StrategyStep("enhanced", "enhanced", 0.70, 6, base_candidates=7, early_exit_ai_score=0.20),
    StrategyStep("enhanced_plus", "enhanced", 0.90, 8, base_candidates=9, early_exit_ai_score=0.18),
    StrategyStep("max_push", "enhanced", 1.00, 10, base_candidates=11, early_exit_ai_score=0.15, skip_if_ai_below=0.15),
)

# Ladder aimed at sub-10% AI detection on hard academic detectors
STEALTH_STRATEGY_LADDER: tuple[StrategyStep, ...] = (
    StrategyStep("standard", "standard", 0.55, 5, base_candidates=6, early_exit_ai_score=0.25, target_ai_score=0.10),
    StrategyStep("enhanced", "enhanced", 0.75, 8, base_candidates=8, early_exit_ai_score=0.15, target_ai_score=0.10),
    StrategyStep("stealth", "stealth", 0.95, 12, base_candidates=10, early_exit_ai_score=0.10, skip_if_ai_below=0.10, target_ai_score=0.10),
    StrategyStep("stealth_plus", "stealth", 1.00, 14, base_candidates=12, early_exit_ai_score=0.08, skip_if_ai_below=0.08, target_ai_score=0.08),
    StrategyStep("stealth_max", "stealth", 1.00, 16, base_candidates=14, early_exit_ai_score=0.05, skip_if_ai_below=0.05, target_ai_score=0.05),
)


def ladder_for_target(target_ai_score: float) -> tuple[StrategyStep, ...]:
    if target_ai_score <= 0.10:
        return STEALTH_STRATEGY_LADDER
    return DEFAULT_STRATEGY_LADDER



@dataclass
class IterationRecord:
    iteration: int
    strategy: str
    preset: str
    intensity: float
    max_attempts: int
    ai_score: float
    mean_cosine: Optional[float]
    elapsed_sec: float
    accepted: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentAgentResult:
    document_id: str
    suite_id: str
    genre: str
    initial_ai_score: float
    final_ai_score: float
    best_text: str
    mean_cosine: Optional[float]
    iterations: List[IterationRecord] = field(default_factory=list)
    iterations_used: int = 0
    reached_target: bool = False
    passed: bool = False
    gate_messages: List[str] = field(default_factory=list)
    weight: float = 1.0

    @property
    def ai_score_delta(self) -> float:
        return self.initial_ai_score - self.final_ai_score

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "suite_id": self.suite_id,
            "genre": self.genre,
            "initial_ai_score": self.initial_ai_score,
            "final_ai_score": self.final_ai_score,
            "ai_score_delta": self.ai_score_delta,
            "mean_cosine": self.mean_cosine,
            "iterations_used": self.iterations_used,
            "reached_target": self.reached_target,
            "passed": self.passed,
            "gate_messages": self.gate_messages,
            "weight": self.weight,
            "iterations": [i.to_dict() for i in self.iterations],
            "best_text_chars": len(self.best_text),
        }


HumanizerFactory = Callable[[HumanizerConfig], SectionHumanizer]


class DetectionMinimizationAgent:
    """
    Drive AI detection down for a single document via escalating strategies.

    Iteration goal: each step should produce a candidate with lower AI score
    than the current best, subject to meaning-preservation constraints.
    """

    def __init__(
        self,
        base_config: HumanizerConfig,
        *,
        strategy_ladder: Optional[Sequence[StrategyStep]] = None,
        humanizer_factory: Optional[HumanizerFactory] = None,
        reuse_humanizer: bool = False,
    ):
        self.base_config = base_config
        self._custom_ladder = strategy_ladder is not None
        self.strategy_ladder = list(strategy_ladder or DEFAULT_STRATEGY_LADDER)
        self.humanizer_factory = humanizer_factory or (lambda cfg: SectionHumanizer(cfg))
        self.reuse_humanizer = reuse_humanizer
        self._cached: Optional[SectionHumanizer] = None

    def _config_for_step(self, step: StrategyStep) -> HumanizerConfig:
        cfg = apply_preset(self.base_config, Preset(step.preset))
        overrides: dict[str, Any] = {
            "intensity": step.intensity,
            "max_attempts": step.max_attempts,
            "progress": False,
        }
        if step.base_candidates is not None:
            overrides["base_candidates"] = step.base_candidates
        if step.early_exit_ai_score is not None:
            overrides["early_exit_ai_score"] = step.early_exit_ai_score
        if step.skip_if_ai_below is not None:
            overrides["skip_if_ai_below"] = step.skip_if_ai_below
        if step.target_ai_score is not None:
            overrides["target_ai_score"] = step.target_ai_score
        return cfg.with_overrides(**overrides)

    def _get_humanizer(self, cfg: HumanizerConfig) -> SectionHumanizer:
        if self.reuse_humanizer:
            if self._cached is None:
                self._cached = self.humanizer_factory(cfg)
            else:
                # Update config / refiner settings on the shared instance
                self._cached.config = cfg
                self._cached.refiner.config = cfg
            return self._cached
        return self.humanizer_factory(cfg)

    @staticmethod
    def _mean_section_cosine(result: HumanizeResult) -> Optional[float]:
        vals = [s.cosine for s in result.report.sections if s.cosine is not None]
        if not vals:
            return None
        return sum(vals) / len(vals)

    def run_document(
        self,
        text: str,
        *,
        document_id: str,
        suite_id: str,
        genre: str = "general",
        weight: float = 1.0,
        target_ai_score: float = 0.25,
        min_cosine: float = 0.85,
        max_iterations: Optional[int] = None,
    ) -> DocumentAgentResult:
        if self._custom_ladder:
            ladder = list(self.strategy_ladder)
        else:
            ladder = list(ladder_for_target(target_ai_score))
        ladder = ladder[: max_iterations or len(ladder)]
        # Baseline score with a light config humanizer (detector only)
        probe = self._get_humanizer(self._config_for_step(ladder[0]))
        initial_ai = probe.score(text)

        best_text = text
        best_ai = initial_ai
        best_cosine: Optional[float] = 1.0
        history: List[IterationRecord] = []

        logger.info(
            "[%s/%s] baseline AI=%.3f target=%.3f",
            suite_id,
            document_id,
            initial_ai,
            target_ai_score,
        )

        if initial_ai <= target_ai_score:
            gate = evaluate_document_gates(
                initial_ai=initial_ai,
                final_ai=initial_ai,
                mean_cosine=1.0,
                target_ai_score=target_ai_score,
                min_cosine=min_cosine,
                require_improvement=False,
            )
            return DocumentAgentResult(
                document_id=document_id,
                suite_id=suite_id,
                genre=genre,
                initial_ai_score=initial_ai,
                final_ai_score=initial_ai,
                best_text=text,
                mean_cosine=1.0,
                iterations=[],
                iterations_used=0,
                reached_target=True,
                passed=gate.passed,
                gate_messages=gate.messages,
                weight=weight,
            )

        for idx, step in enumerate(ladder, start=1):
            cfg = self._config_for_step(step)
            humanizer = self._get_humanizer(cfg)
            t0 = time.perf_counter()
            try:
                result = humanizer.humanize_full_text(text, preset=step.preset)
            except Exception as exc:
                logger.exception("Iteration %s failed for %s", step.name, document_id)
                history.append(
                    IterationRecord(
                        iteration=idx,
                        strategy=step.name,
                        preset=step.preset,
                        intensity=step.intensity,
                        max_attempts=step.max_attempts,
                        ai_score=best_ai,
                        mean_cosine=best_cosine,
                        elapsed_sec=time.perf_counter() - t0,
                        accepted=False,
                        reason=f"error: {exc}",
                    )
                )
                continue

            elapsed = time.perf_counter() - t0
            ai_score = result.report.final_ai_score
            if ai_score is None:
                ai_score = humanizer.score(result.text)
            mean_cos = self._mean_section_cosine(result)

            meaning_ok = mean_cos is None or mean_cos >= min_cosine
            improved = ai_score < best_ai - 1e-6
            accepted = meaning_ok and (improved or ai_score <= target_ai_score)
            reason = "accepted"
            if not meaning_ok:
                reason = "rejected: meaning below min_cosine"
            elif not improved and ai_score > target_ai_score:
                reason = "rejected: no AI-score improvement"

            history.append(
                IterationRecord(
                    iteration=idx,
                    strategy=step.name,
                    preset=step.preset,
                    intensity=step.intensity,
                    max_attempts=step.max_attempts,
                    ai_score=float(ai_score),
                    mean_cosine=mean_cos,
                    elapsed_sec=elapsed,
                    accepted=accepted,
                    reason=reason,
                )
            )

            logger.info(
                "[%s/%s] iter %d %s AI=%.3f cosine=%s accepted=%s",
                suite_id,
                document_id,
                idx,
                step.name,
                ai_score,
                f"{mean_cos:.3f}" if mean_cos is not None else "n/a",
                accepted,
            )

            if accepted and ai_score <= best_ai:
                best_text = result.text
                best_ai = float(ai_score)
                best_cosine = mean_cos

            if best_ai <= target_ai_score and (
                best_cosine is None or best_cosine >= min_cosine
            ):
                break

        gate = evaluate_document_gates(
            initial_ai=initial_ai,
            final_ai=best_ai,
            mean_cosine=best_cosine,
            target_ai_score=target_ai_score,
            min_cosine=min_cosine,
            require_improvement=True,
        )

        return DocumentAgentResult(
            document_id=document_id,
            suite_id=suite_id,
            genre=genre,
            initial_ai_score=initial_ai,
            final_ai_score=best_ai,
            best_text=best_text,
            mean_cosine=best_cosine,
            iterations=history,
            iterations_used=len(history),
            reached_target=best_ai <= target_ai_score,
            passed=gate.passed,
            gate_messages=gate.messages,
            weight=weight,
        )
