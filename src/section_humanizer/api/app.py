"""Local FastAPI application for humanize / score endpoints."""

from __future__ import annotations

import logging
from typing import Any, Optional

from section_humanizer.config import HumanizerConfig, Preset, apply_preset, config_from_args
from section_humanizer.pipeline.humanizer import SectionHumanizer

logger = logging.getLogger("section_humanizer")

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field

    class HumanizeRequest(BaseModel):
        content: str = Field(..., min_length=1, description="Text to humanize")
        preset: str = Field("standard", description="light | standard | enhanced")
        intensity: Optional[float] = Field(None, ge=0.0, le=1.0)
        max_attempts: Optional[int] = Field(None, ge=1, le=20)
        include_report: bool = True

    class ScoreRequest(BaseModel):
        content: str = Field(..., min_length=1)
        preset: str = "standard"

except ImportError:  # pragma: no cover
    FastAPI = None  # type: ignore
    HumanizeRequest = None  # type: ignore
    ScoreRequest = None  # type: ignore


def create_app(config: Optional[HumanizerConfig] = None):
    if FastAPI is None:  # pragma: no cover
        raise ImportError("API extras required: pip install 'section-humanizer[api]'")

    base_config = config or HumanizerConfig()
    app = FastAPI(
        title="Section-Aware Humanizer",
        description="Local hierarchical AI-text humanizer (no external API calls).",
        version="1.0.0",
    )

    _humanizers: dict[str, SectionHumanizer] = {}

    def get_humanizer(preset: str = "standard", **overrides: Any) -> SectionHumanizer:
        if overrides:
            cfg = apply_preset(base_config, preset)
            for k, v in overrides.items():
                if v is not None and hasattr(cfg, k):
                    cfg = cfg.with_overrides(**{k: v})
            return SectionHumanizer(cfg)

        if preset not in _humanizers:
            cfg = apply_preset(base_config, preset)
            _humanizers[preset] = SectionHumanizer(cfg)
        return _humanizers[preset]

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/health")
    def health_v1() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/humanize")
    def humanize(body: HumanizeRequest) -> dict[str, Any]:
        try:
            Preset(body.preset.lower())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid preset: {body.preset}") from exc

        overrides: dict[str, Any] = {}
        if body.intensity is not None:
            overrides["intensity"] = body.intensity
        if body.max_attempts is not None:
            overrides["max_attempts"] = body.max_attempts

        try:
            humanizer = get_humanizer(body.preset.lower(), **overrides)
            result = humanizer.humanize_full_text(body.content, preset=body.preset.lower())
        except Exception as exc:
            logger.exception("Humanize failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        payload: dict[str, Any] = {
            "status": "success",
            "result": result.text,
            "initial_ai_score": result.report.initial_ai_score,
            "final_ai_score": result.report.final_ai_score,
            "word_count": len(body.content.split()),
        }
        if body.include_report:
            payload["report"] = result.report.to_dict()
        return payload

    @app.post("/v1/score")
    def score(body: ScoreRequest) -> dict[str, Any]:
        try:
            humanizer = get_humanizer(body.preset.lower())
            ai_score = humanizer.score(body.content)
        except Exception as exc:
            logger.exception("Score failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {
            "status": "success",
            "ai_score": ai_score,
            "word_count": len(body.content.split()),
        }

    @app.post("/api/humanizer/")
    def humanize_alias(body: HumanizeRequest) -> dict[str, Any]:
        return humanize(body)

    return app


try:
    app = create_app(config_from_args(preset="standard", fast=True))
except Exception:  # pragma: no cover
    app = None  # type: ignore
