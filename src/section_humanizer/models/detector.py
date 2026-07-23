"""Local AI-likelihood detector wrapper."""

from __future__ import annotations

import logging
from typing import Any, Optional

from transformers import pipeline

from section_humanizer.models.device import pipeline_device

logger = logging.getLogger("section_humanizer")


class AIDetector:
    def __init__(
        self,
        model_name: str = "Hello-SimpleAI/chatgpt-detector-roberta",
        *,
        device: int = -1,
        max_length: int = 512,
    ):
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self._pipe: Any = None

    def _ensure(self) -> None:
        if self._pipe is not None:
            return
        logger.info("Loading AI detector: %s", self.model_name)
        self._pipe = pipeline(
            "text-classification",
            model=self.model_name,
            tokenizer=self.model_name,
            device=pipeline_device(self.device),
            truncation=True,
            max_length=self.max_length,
            top_k=None,
        )

    def score(self, text: str) -> float:
        """Return probability that text is AI-generated in [0, 1]."""
        if not text.strip():
            return 0.0
        self._ensure()
        result = self._pipe(text[: self.max_length * 4])[0]
        # result is a list of {label, score} when top_k=None
        if isinstance(result, dict):
            result = [result]
        return self._extract_ai_score(result)

    @staticmethod
    def _extract_ai_score(label_scores: list[dict]) -> float:
        for item in label_scores:
            label = str(item.get("label", "")).lower()
            if "ai" in label or "chatgpt" in label or "machine" in label or label in {"label_1", "1"}:
                return float(item["score"])
            if "fake" in label:
                return float(item["score"])
        # Fallback: assume second class is AI-ish if binary
        if len(label_scores) > 1:
            return float(label_scores[1]["score"])
        return float(label_scores[0]["score"]) if label_scores else 0.5
