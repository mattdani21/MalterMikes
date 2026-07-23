"""CLI and API tests (mocked humanizer where needed)."""

import json
from unittest.mock import MagicMock, patch

import pytest

from section_humanizer.cli import build_parser, main
from section_humanizer.config import Preset, apply_preset, config_from_args
from section_humanizer.reporting import HumanizeReport, SectionReport
from section_humanizer.pipeline.humanizer import HumanizeResult


def test_presets():
    light = apply_preset(config_from_args(preset="standard"), Preset.LIGHT)
    enhanced = apply_preset(config_from_args(preset="standard"), Preset.ENHANCED)
    assert light.intensity < enhanced.intensity
    assert light.max_attempts < enhanced.max_attempts


def test_fast_profile_swaps_entailment_model():
    cfg = config_from_args(preset="standard", fast=True)
    assert "distilbert" in cfg.models.entailment_model.lower()


def test_cli_help(capsys):
    parser = build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_cli_humanize_flat_flags(tmp_path, capsys):
    inp = tmp_path / "in.txt"
    out = tmp_path / "out.txt"
    report = tmp_path / "report.json"
    inp.write_text("Hello world from AI.", encoding="utf-8")

    fake_result = HumanizeResult(
        text="Hello world from a person.",
        report=HumanizeReport(
            initial_ai_score=0.9,
            final_ai_score=0.2,
            sections=[
                SectionReport(
                    chapter_index=0,
                    section_index=0,
                    original="Hello world from AI.",
                    rewritten="Hello world from a person.",
                    initial_ai_score=0.9,
                    final_ai_score=0.2,
                )
            ],
            preset="standard",
            intensity=0.5,
        ),
    )

    with patch("section_humanizer.cli.SectionHumanizer") as cls:
        instance = cls.return_value
        instance.humanize_full_text.return_value = fake_result
        with pytest.raises(SystemExit) as exc:
            main(["-i", str(inp), "-o", str(out), "--report", str(report), "--fast"])
        assert exc.value.code == 0

    assert out.read_text(encoding="utf-8") == "Hello world from a person."
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["final_ai_score"] == 0.2


def test_cli_score(tmp_path, capsys):
    inp = tmp_path / "in.txt"
    inp.write_text("Some text", encoding="utf-8")
    with patch("section_humanizer.cli.SectionHumanizer") as cls:
        cls.return_value.score.return_value = 0.42
        with pytest.raises(SystemExit) as exc:
            main(["score", "-i", str(inp), "--json"])
        assert exc.value.code == 0
    captured = capsys.readouterr().out
    assert "0.42" in captured


def test_api_health_and_endpoints():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from section_humanizer.api.app import create_app
    from section_humanizer.config import HumanizerConfig

    app = create_app(HumanizerConfig(use_nli=False, progress=False))

    fake_result = HumanizeResult(
        text="rewritten",
        report=HumanizeReport(initial_ai_score=0.8, final_ai_score=0.2, sections=[]),
    )

    with patch("section_humanizer.api.app.SectionHumanizer") as cls:
        inst = cls.return_value
        inst.humanize_full_text.return_value = fake_result
        inst.score.return_value = 0.33
        client = TestClient(app)
        assert client.get("/health").json()["status"] == "ok"
        h = client.post("/v1/humanize", json={"content": "hello there", "include_report": True})
        assert h.status_code == 200
        body = h.json()
        assert body["result"] == "rewritten"
        assert body["final_ai_score"] == 0.2
        s = client.post("/v1/score", json={"content": "hello there"})
        assert s.status_code == 200
        assert s.json()["ai_score"] == 0.33
