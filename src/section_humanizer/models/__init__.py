"""Local model wrappers."""

from section_humanizer.models.detector import AIDetector
from section_humanizer.models.nli import NLIEntailment
from section_humanizer.models.paraphraser import Paraphraser
from section_humanizer.models.similarity import SimilarityScorer

__all__ = [
    "AIDetector",
    "NLIEntailment",
    "Paraphraser",
    "SimilarityScorer",
]
