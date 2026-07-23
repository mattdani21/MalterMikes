"""Meaning-preservation gate: cosine similarity with NLI borderline check."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from section_humanizer.models.nli import NLIEntailment
    from section_humanizer.models.similarity import SimilarityScorer

logger = logging.getLogger("section_humanizer")


@dataclass
class MeaningGateResult:
    accepted: bool
    cosine: float
    nli_used: bool = False
    nli_label: Optional[str] = None
    nli_score: Optional[float] = None


class MeaningGate:
    """
    Accept if cosine >= threshold.
    Else if cosine >= threshold - margin and NLI says entailment / strong neutral, accept.
    Else reject (do not accept heavily drifted text via NLI alone).
    """

    def __init__(
        self,
        similarity: "SimilarityScorer",
        *,
        nli: Optional["NLIEntailment"] = None,
        threshold: float = 0.90,
        margin: float = 0.08,
        use_nli: bool = True,
    ):
        self.similarity = similarity
        self.nli = nli
        self.threshold = threshold
        self.margin = margin
        self.use_nli = use_nli and nli is not None

    def evaluate(self, original: str, rewritten: str) -> MeaningGateResult:
        if original.strip() == rewritten.strip():
            return MeaningGateResult(accepted=True, cosine=1.0)

        cosine = self.similarity.cosine(original, rewritten)
        if cosine >= self.threshold:
            return MeaningGateResult(accepted=True, cosine=cosine)

        borderline = cosine >= (self.threshold - self.margin)
        if not borderline or not self.use_nli or self.nli is None:
            return MeaningGateResult(accepted=False, cosine=cosine)

        label, score = self.nli.check(original, rewritten)
        accepted = False
        if label == "entailment":
            accepted = True
        elif label == "neutral" and score >= self.nli.neutral_min_score:
            accepted = True

        return MeaningGateResult(
            accepted=accepted,
            cosine=cosine,
            nli_used=True,
            nli_label=label,
            nli_score=score,
        )

    def preserved(self, original: str, rewritten: str) -> bool:
        return self.evaluate(original, rewritten).accepted
