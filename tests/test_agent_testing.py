"""Unit tests for agent testing suites, gates, and iterative minimization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from section_humanizer.agent_testing.agent import (
    DEFAULT_STRATEGY_LADDER,
    DetectionMinimizationAgent,
)
from section_humanizer.agent_testing.gates import (
    GateConfig,
    evaluate_document_gates,
    evaluate_suite_gates,
)
from section_humanizer.agent_testing.mocks import MockDetector, build_mock_humanizer
from section_humanizer.agent_testing.runner import AgentTestRunner, render_markdown_summary
from section_humanizer.agent_testing.suites import (
    default_suites_root,
    list_suite_summaries,
    load_registry,
    load_suite,
    load_suites,
)
from section_humanizer.config import HumanizerConfig, config_from_args


ROOT = Path(__file__).resolve().parents[1]
SUITES = ROOT / "suites"


def test_suites_root_exists():
    root = default_suites_root()
    assert root.is_dir()
    assert (root / "registry.json").is_file()


def test_registry_primary_is_academic():
    reg = load_registry(SUITES)
    assert reg.primary_suite == "academic"
    assert "dissertation" in reg.primary_genres
    assert "academic" in reg.suite_ids


def test_academic_suite_has_dissertation_docs():
    suite = load_suite("academic", root=SUITES)
    assert suite.priority == 1
    assert suite.target_ai_score <= 0.10
    genres = {d.genre for d in suite.documents}
    assert "dissertation" in genres
    assert "thesis" in genres
    assert len(suite.documents) >= 5
    assert any(d.id == "lbca_abstract_target" for d in suite.documents)
    for doc in suite.documents:
        assert doc.text.strip()
        assert len(doc.text.split()) > 40


def test_list_and_load_all_suites():
    summaries = list_suite_summaries(SUITES)
    ids = [s["id"] for s in summaries]
    assert ids[0] == "academic"
    assert set(ids) >= {"academic", "essays", "professional", "creative"}
    suites = load_suites(root=SUITES)
    assert len(suites) == len(summaries)


def test_genre_filter_dissertation_only():
    suites = load_suites(root=SUITES, genres=["dissertation"])
    assert len(suites) == 1
    assert suites[0].id == "academic"
    assert all(d.genre == "dissertation" for d in suites[0].documents)
    assert len(suites[0].documents) >= 3
    assert any(d.id == "lbca_abstract_target" for d in suites[0].documents)


def test_document_gates():
    ok = evaluate_document_gates(
        initial_ai=0.8,
        final_ai=0.2,
        mean_cosine=0.9,
        target_ai_score=0.25,
        min_cosine=0.85,
    )
    assert ok.passed
    fail = evaluate_document_gates(
        initial_ai=0.8,
        final_ai=0.5,
        mean_cosine=0.9,
        target_ai_score=0.25,
        min_cosine=0.85,
    )
    assert not fail.passed


def test_suite_gates_failure_rate():
    docs = [
        {
            "passed": True,
            "initial_ai_score": 0.8,
            "final_ai_score": 0.2,
            "mean_cosine": 0.9,
        },
        {
            "passed": False,
            "initial_ai_score": 0.8,
            "final_ai_score": 0.5,
            "mean_cosine": 0.9,
        },
    ]
    strict = evaluate_suite_gates(docs, GateConfig(target_ai_score=0.25, max_failure_rate=0.0))
    assert not strict.passed
    loose = evaluate_suite_gates(docs, GateConfig(target_ai_score=0.6, max_failure_rate=0.5, min_score_delta=0.05))
    assert loose.checks["failure_rate_ok"]


def test_mock_detector_decreases_with_humanization_level():
    det = MockDetector()
    baseline = det.score("Furthermore, this dissertation additionally reports results. Moreover, therefore.")
    light = det.score("[humanized L3] Furthermore, this dissertation additionally reports results.")
    strong = det.score("[humanized L11] Furthermore, this dissertation additionally reports results.")
    assert baseline > light > strong
    assert strong <= 0.25


def test_agent_drives_score_down_on_academic_excerpt():
    cfg = HumanizerConfig(use_nli=False, progress=False, seed=0)
    agent = DetectionMinimizationAgent(
        cfg,
        strategy_ladder=DEFAULT_STRATEGY_LADDER,
        humanizer_factory=build_mock_humanizer,
        reuse_humanizer=True,
    )
    text = Path(SUITES / "academic" / "thesis_abstract.txt").read_text(encoding="utf-8")
    result = agent.run_document(
        text,
        document_id="thesis_abstract",
        suite_id="academic",
        genre="thesis",
        target_ai_score=0.25,
        min_cosine=0.85,
        max_iterations=5,
    )
    assert result.final_ai_score < result.initial_ai_score
    assert result.reached_target
    assert result.passed
    assert result.iterations_used >= 1
    # Trajectory should be non-increasing among accepted steps' best
    assert result.ai_score_delta > 0


@pytest.mark.agent
def test_runner_academic_suite_mock():
    cfg = config_from_args(preset="standard", progress=False)
    cfg = cfg.with_overrides(use_nli=False)
    runner = AgentTestRunner(
        cfg,
        suites_root=SUITES,
        humanizer_factory=build_mock_humanizer,
        mock=True,
        output_dir=ROOT / "artifacts" / "agent_reports_test",
        write_rewrites=False,
    )
    summary = runner.run(suite_ids=["academic"], max_iterations=5, min_score_delta=0.05)
    assert summary.academic_passed is True
    assert summary.passed is True
    assert summary.dissertation_mean_final_ai is not None
    assert summary.dissertation_mean_final_ai <= 0.25
    academic = summary.suites[0]
    academic_data = academic.to_dict()
    assert academic_data["pass_count"] == academic_data["document_count"]
    md = render_markdown_summary(summary)
    assert "Academic Writing" in md
    assert "dissertation_lit_review" in md


@pytest.mark.agent
def test_runner_all_suites_mock():
    cfg = config_from_args(preset="standard", progress=False)
    cfg = cfg.with_overrides(use_nli=False)
    runner = AgentTestRunner(
        cfg,
        suites_root=SUITES,
        humanizer_factory=build_mock_humanizer,
        mock=True,
    )
    summary = runner.run(max_iterations=5, gate_failure_rate=0.0, min_score_delta=0.05)
    data = summary.to_dict()
    assert data["suite_count"] == 4
    assert data["passed"] is True
    assert data["overall_mean_ai_delta"] > 0.2


def test_cli_agent_test_list(capsys):
    from section_humanizer.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["agent-test", "--list-suites", "--suites-root", str(SUITES)])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "academic" in out


def test_cli_agent_test_mock_academic(tmp_path):
    from section_humanizer.cli import main

    out = tmp_path / "reports"
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "agent-test",
                "--mock",
                "--suite",
                "academic",
                "--suites-root",
                str(SUITES),
                "--out",
                str(out),
                "--quiet",
            ]
        )
    assert exc.value.code == 0
    report = json.loads((out / "agent_report.json").read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["academic_passed"] is True
    assert (out / "agent_report.md").is_file()
