"""Sentence embedding cosine similarity for meaning preservation."""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger("section_humanizer")


class SimilarityScorer:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", *, device: int = -1):
        self.model_name = model_name
        self.device = device
        self._model = None

    def _ensure(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        from section_humanizer.models.device import resolve_torch_device

        logger.info("Loading similarity model: %s", self.model_name)
        torch_device = resolve_torch_device(self.device)
        self._model = SentenceTransformer(self.model_name, device=torch_device)

    def cosine(self, a: str, b: str) -> float:
        if not a.strip() or not b.strip():
            return 0.0
        self._ensure()
        from sentence_transformers import util

        emb_a = self._model.encode(a, convert_to_tensor=True)
        emb_b = self._model.encode(b, convert_to_tensor=True)
        return float(util.pytorch_cos_sim(emb_a, emb_b).item())
