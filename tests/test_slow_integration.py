"""Optional slow integration smoke test (real model download)."""

import os

import pytest


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("RUN_SLOW_TESTS") != "1",
    reason="Set RUN_SLOW_TESTS=1 to download and run real models",
)
def test_smoke_real_models_short_text():
    from section_humanizer.config import config_from_args
    from section_humanizer.pipeline.humanizer import SectionHumanizer

    cfg = config_from_args(
        preset="light",
        fast=True,
        use_nli=True,
        max_attempts=1,
        progress=False,
        seed=0,
    )
    # Force tiny candidate budget for smoke
    cfg = cfg.with_overrides(base_candidates=1, candidate_growth=0, max_attempts=1)

    humanizer = SectionHumanizer(cfg)
    text = "Artificial intelligence can draft essays quickly."
    result = humanizer.humanize_full_text(text)
    assert result.text.strip()
    assert result.report.final_ai_score is not None
