"""MNLI entailment wrapper for meaning verification."""

from __future__ import annotations

import logging
from typing import Any, Optional

from transformers import pipeline

from section_humanizer.models.device import pipeline_device

logger = logging.getLogger("section_humanizer")


class NLIEntailment:
    def __init__(
        self,
        model_name: str = "roberta-large-mnli",
        *,
        device: int = -1,
        neutral_min_score: float = 0.70,
    ):
        self.model_name = model_name
        self.device = device
        self.neutral_min_score = neutral_min_score
        self._pipe: Any = None

    def _ensure(self) -> None:
        if self._pipe is not None:
            return
        logger.info("Loading entailment model: %s", self.model_name)
        self._pipe = pipeline(
            "text-classification",
            model=self.model_name,
            tokenizer=self.model_name,
            device=pipeline_device(self.device),
            truncation=True,
        )

    def check(self, premise: str, hypothesis: str) -> tuple[str, float]:
        """Return (label, score) for premise → hypothesis."""
        self._ensure()
        # transformers MNLI pipelines typically accept text + text_pair
        try:
            result = self._pipe({"text": premise, "text_pair": hypothesis})[0]
        except Exception:
            # Fallback for models that expect a single concatenated string
            result = self._pipe(f"{premise} </s></s> {hypothesis}")[0]
        label = str(result["label"]).lower()
        score = float(result["score"])
        # Normalize labels like LABEL_0 / entailment / ENTAILMENT
        if "entail" in label or label in {"label_2", "2"}:
            label = "entailment"
        elif "contradict" in label or label in {"label_0", "0"}:
            label = "contradiction"
        elif "neutral" in label or label in {"label_1", "1"}:
            label = "neutral"
        return label, score

    def preserves_meaning(self, original: str, rewritten: str) -> bool:
        label, score = self.check(original, rewritten)
        if label == "entailment":
            return True
        if label == "neutral" and score >= self.neutral_min_score:
            return True
        return False
