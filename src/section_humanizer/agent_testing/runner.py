"""Suite runner for iterative agent testing."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional, Sequence

from section_humanizer.agent_testing.agent import (
    DEFAULT_STRATEGY_LADDER,
    DetectionMinimizationAgent,
    DocumentAgentResult,
    HumanizerFactory,
    StrategyStep,
)
from section_humanizer.agent_testing.gates import (
    GateConfig,
    evaluate_suite_gates,
    weighted_mean,
)
from section_humanizer.agent_testing.suites import (
    TestSuite,
    load_registry,
    load_suites,
)
from section_humanizer.config import HumanizerConfig

logger = logging.getLogger("section_humanizer.agent")


@dataclass
class SuiteRunResult:
    suite_id: str
    suite_name: str
    weight: float
    target_ai_score: float
    documents: List[DocumentAgentResult] = field(default_factory=list)
    passed: bool = False
    gate: dict[str, Any] = field(default_factory=dict)
    elapsed_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        doc_dicts = [d.to_dict() for d in self.documents]
        initials = [d.initial_ai_score for d in self.documents]
        finals = [d.final_ai_score for d in self.documents]
        weights = [d.weight for d in self.documents]
        cosines = [d.mean_cosine for d in self.documents if d.mean_cosine is not None]
        return {
            "suite_id": self.suite_id,
            "suite_name": self.suite_name,
            "weight": self.weight,
            "target_ai_score": self.target_ai_score,
            "passed": self.passed,
            "gate": self.gate,
            "elapsed_sec": self.elapsed_sec,
            "document_count": len(self.documents),
            "pass_count": sum(1 for d in self.documents if d.passed),
            "mean_initial_ai": weighted_mean(initials, weights) if initials else None,
            "mean_final_ai": weighted_mean(finals, weights) if finals else None,
            "mean_ai_delta": (
                weighted_mean(initials, weights) - weighted_mean(finals, weights)
                if initials and finals
                else None
            ),
            "mean_cosine": sum(cosines) / len(cosines) if cosines else None,
            "documents": doc_dicts,
        }


@dataclass
class RunSummary:
    started_at: str
    finished_at: str
    elapsed_sec: float
    mock: bool
    primary_suite: str
    suites: List[SuiteRunResult] = field(default_factory=list)
    passed: bool = False
    academic_passed: Optional[bool] = None
    dissertation_mean_final_ai: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        suite_dicts = [s.to_dict() for s in self.suites]
        # Weighted overall across suites
        finals = []
        initials = []
        weights = []
        for s in self.suites:
            sd = s.to_dict()
            if sd["mean_final_ai"] is None:
                continue
            finals.append(sd["mean_final_ai"])
            initials.append(sd["mean_initial_ai"])
            weights.append(s.weight)
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_sec": self.elapsed_sec,
            "mock": self.mock,
            "primary_suite": self.primary_suite,
            "passed": self.passed,
            "academic_passed": self.academic_passed,
            "dissertation_mean_final_ai": self.dissertation_mean_final_ai,
            "suite_count": len(self.suites),
            "suites_passed": sum(1 for s in self.suites if s.passed),
            "overall_mean_initial_ai": weighted_mean(initials, weights) if initials else None,
            "overall_mean_final_ai": weighted_mean(finals, weights) if finals else None,
            "overall_mean_ai_delta": (
                weighted_mean(initials, weights) - weighted_mean(finals, weights)
                if initials and finals
                else None
            ),
            "suites": suite_dicts,
        }


class AgentTestRunner:
    """Run detection-minimization agents across one or more suites."""

    def __init__(
        self,
        base_config: HumanizerConfig,
        *,
        suites_root: Optional[Path] = None,
        strategy_ladder: Optional[Sequence[StrategyStep]] = None,
        humanizer_factory: Optional[HumanizerFactory] = None,
        mock: bool = False,
        write_rewrites: bool = False,
        output_dir: Optional[Path] = None,
    ):
        self.base_config = base_config
        self.suites_root = suites_root
        self.strategy_ladder = list(strategy_ladder or DEFAULT_STRATEGY_LADDER)
        self.humanizer_factory = humanizer_factory
        self.mock = mock
        self.write_rewrites = write_rewrites
        self.output_dir = Path(output_dir) if output_dir else None

    def run(
        self,
        *,
        suite_ids: Optional[Sequence[str]] = None,
        genres: Optional[Sequence[str]] = None,
        max_iterations: Optional[int] = None,
        gate_failure_rate: float = 0.0,
        min_score_delta: float = 0.05,
    ) -> RunSummary:
        started = datetime.now(timezone.utc)
        t0 = time.perf_counter()
        registry = load_registry(self.suites_root)
        suites = load_suites(suite_ids, root=self.suites_root, genres=genres)

        agent = DetectionMinimizationAgent(
            self.base_config,
            strategy_ladder=self.strategy_ladder,
            humanizer_factory=self.humanizer_factory,
            reuse_humanizer=self.mock,
        )

        suite_results: List[SuiteRunResult] = []
        for suite in suites:
            suite_results.append(
                self._run_suite(
                    agent,
                    suite,
                    max_iterations=max_iterations,
                    gate_failure_rate=gate_failure_rate,
                    min_score_delta=min_score_delta,
                )
            )

        finished = datetime.now(timezone.utc)
        elapsed = time.perf_counter() - t0

        academic = next((s for s in suite_results if s.suite_id == "academic"), None)
        dissertation_scores = [
            d.final_ai_score
            for s in suite_results
            for d in s.documents
            if d.genre in {"dissertation", "thesis"}
        ]

        summary = RunSummary(
            started_at=started.isoformat(),
            finished_at=finished.isoformat(),
            elapsed_sec=elapsed,
            mock=self.mock,
            primary_suite=registry.primary_suite,
            suites=suite_results,
            passed=all(s.passed for s in suite_results) if suite_results else False,
            academic_passed=academic.passed if academic else None,
            dissertation_mean_final_ai=(
                sum(dissertation_scores) / len(dissertation_scores)
                if dissertation_scores
                else None
            ),
        )
        return summary

    def _run_suite(
        self,
        agent: DetectionMinimizationAgent,
        suite: TestSuite,
        *,
        max_iterations: Optional[int],
        gate_failure_rate: float,
        min_score_delta: float,
    ) -> SuiteRunResult:
        logger.info("=== Suite %s (%d docs) ===", suite.id, len(suite.documents))
        t0 = time.perf_counter()
        docs: List[DocumentAgentResult] = []

        for doc in suite.documents:
            result = agent.run_document(
                doc.text,
                document_id=doc.id,
                suite_id=suite.id,
                genre=doc.genre,
                weight=doc.weight,
                target_ai_score=suite.target_ai_score,
                min_cosine=suite.min_cosine,
                max_iterations=max_iterations or suite.max_iterations,
            )
            docs.append(result)

            if self.write_rewrites and self.output_dir:
                out_dir = self.output_dir / "rewrites" / suite.id
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / f"{doc.id}.txt").write_text(result.best_text, encoding="utf-8")

        gate_cfg = GateConfig(
            target_ai_score=suite.target_ai_score,
            min_mean_cosine=suite.min_cosine,
            min_score_delta=min_score_delta,
            max_failure_rate=gate_failure_rate,
        )
        gate = evaluate_suite_gates([d.to_dict() for d in docs], gate_cfg)

        return SuiteRunResult(
            suite_id=suite.id,
            suite_name=suite.name,
            weight=suite.weight,
            target_ai_score=suite.target_ai_score,
            documents=docs,
            passed=gate.passed,
            gate=gate.to_dict(),
            elapsed_sec=time.perf_counter() - t0,
        )


def write_report(summary: RunSummary, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")


def render_markdown_summary(summary: RunSummary) -> str:
    data = summary.to_dict()
    lines = [
        "# Agent Test Report",
        "",
        f"- Started: `{data['started_at']}`",
        f"- Elapsed: `{data['elapsed_sec']:.2f}s`",
        f"- Passed: **{data['passed']}**",
        f"- Academic suite passed: `{data['academic_passed']}`",
        f"- Dissertation mean final AI: `{data['dissertation_mean_final_ai']}`",
        f"- Overall AI: `{data['overall_mean_initial_ai']}` → `{data['overall_mean_final_ai']}` "
        f"(Δ `{data['overall_mean_ai_delta']}`)",
        "",
        "## Suites",
        "",
    ]
    for suite in data["suites"]:
        lines.append(
            f"### {suite['suite_name']} (`{suite['suite_id']}`) — "
            f"{'PASS' if suite['passed'] else 'FAIL'}"
        )
        lines.append(
            f"- AI: `{suite['mean_initial_ai']}` → `{suite['mean_final_ai']}` "
            f"(Δ `{suite['mean_ai_delta']}`)"
        )
        lines.append(
            f"- Docs passed: `{suite['pass_count']}/{suite['document_count']}` · "
            f"cosine `{suite['mean_cosine']}`"
        )
        lines.append("")
        lines.append("| Document | Genre | Initial | Final | Δ | Iters | Pass |")
        lines.append("|---|---|---:|---:|---:|---:|:---:|")
        for doc in suite["documents"]:
            lines.append(
                f"| `{doc['document_id']}` | {doc['genre']} | "
                f"{doc['initial_ai_score']:.3f} | {doc['final_ai_score']:.3f} | "
                f"{doc['ai_score_delta']:.3f} | {doc['iterations_used']} | "
                f"{'✓' if doc['passed'] else '✗'} |"
            )
        lines.append("")
    return "\n".join(lines)
