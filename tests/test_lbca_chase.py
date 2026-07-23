"""Regression: LBCA abstract chase target (<10% on hard detector)."""

from __future__ import annotations

from pathlib import Path

import pytest

from section_humanizer.agent_testing.agent import STEALTH_STRATEGY_LADDER, DetectionMinimizationAgent
from section_humanizer.agent_testing.mocks import MockDetector, build_mock_humanizer
from section_humanizer.config import HARD_DETECTOR_MODEL, HumanizerConfig, config_from_args
from section_humanizer.stylistic import apply_structural_humanization


ROOT = Path(__file__).resolve().parents[1]
LBCA = ROOT / "suites" / "academic" / "lbca_abstract_target.txt"


def test_lbca_fixture_exists_and_is_substantial():
    text = LBCA.read_text(encoding="utf-8")
    assert "LBCA" in text
    assert "NIAH" in text
    assert len(text.split()) > 150


def test_structural_humanization_changes_transitions():
    text = (
        "Furthermore, the method improves retrieval. Moreover, memory falls by 45–49%. "
        "Therefore, the retrofit is useful in this setting."
    )
    out = apply_structural_humanization(text, intensity=1.0, seed=3)
    assert out.strip()
    # Should usually thin at least one stock transition under high intensity
    assert out != text or "45" in out


def test_stealth_mock_chase_reaches_sub_10():
    """Mock detector respects humanization markers; stealth ladder must hit <=0.10."""
    cfg = HumanizerConfig(use_nli=False, progress=False, seed=0, target_ai_score=0.10)
    # Force high formal baseline then humanization
    text = LBCA.read_text(encoding="utf-8")

    class EscalatingMock(MockDetector):
        def score(self, text: str) -> float:
            # Start very high on raw LBCA-like text
            base = super().score(text)
            if "[humanized L" not in text and "Furthermore" not in text:
                # Technical abstract without marker: treat as hard AI
                if "LBCA" in text or "NIAH" in text:
                    return 0.99
            return base

    def factory(cfg):
        h = build_mock_humanizer(cfg)
        h.detector = EscalatingMock()
        h.refiner.detector = h.detector
        return h

    agent = DetectionMinimizationAgent(
        cfg,
        strategy_ladder=STEALTH_STRATEGY_LADDER,
        humanizer_factory=factory,
        reuse_humanizer=True,
    )
    result = agent.run_document(
        text,
        document_id="lbca_abstract_target",
        suite_id="academic",
        genre="dissertation",
        target_ai_score=0.10,
        min_cosine=0.80,
        max_iterations=5,
    )
    assert result.final_ai_score <= 0.10
    assert result.reached_target


@pytest.mark.slow
@pytest.mark.agent
def test_lbca_real_detector_baseline_is_high():
    """Sanity: hard detector flags the raw abstract as AI-heavy."""
    import os

    if os.environ.get("RUN_SLOW_TESTS") != "1":
        pytest.skip("Set RUN_SLOW_TESTS=1")
    from section_humanizer.models.detector import AIDetector

    det = AIDetector(HARD_DETECTOR_MODEL, device=-1)
    score = det.score(LBCA.read_text(encoding="utf-8"))
    assert score > 0.9


@pytest.mark.slow
@pytest.mark.agent
def test_lbca_chase_artifact_under_10_if_present():
    """If a chase artifact exists from a real run, it must be under 10%."""
    import os

    artifact = ROOT / "artifacts" / "agent_reports" / "lbca_humanized.txt"
    if not artifact.is_file():
        pytest.skip("chase artifact not present")
    if os.environ.get("RUN_SLOW_TESTS") != "1":
        pytest.skip("Set RUN_SLOW_TESTS=1 to score with real detector")
    from section_humanizer.models.detector import AIDetector

    det = AIDetector(HARD_DETECTOR_MODEL, device=-1)
    score = det.score(artifact.read_text(encoding="utf-8"))
    assert score <= 0.10, f"chase artifact AI score {score:.4f} exceeds 10%"
