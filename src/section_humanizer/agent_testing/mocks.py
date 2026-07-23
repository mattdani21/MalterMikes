"""Mock humanizer components for agent testing without model downloads."""

from __future__ import annotations

from typing import List, Optional

from section_humanizer.config import HumanizerConfig
from section_humanizer.pipeline.humanizer import SectionHumanizer
from section_humanizer.pipeline.meaning_gate import MeaningGate
from section_humanizer.pipeline.refinement import SectionRefiner


class MockParaphraser:
    """Produces rewrites whose 'human-ness' scales with intensity / attempts."""

    def paraphrase(self, text, *, context="", num_return_sequences=5, **kwargs):
        # Marker encodes strength hints for the mock detector
        strength = min(num_return_sequences, 12)
        return [
            f"[humanized L{strength}] {text}",
            f"[humanized L{max(1, strength - 2)}] {text}",
            text,
        ][:num_return_sequences]


class MockDetector:
    """
    Heuristic AI scorer for agent tests.

    Baseline AI text scores high; stronger humanization markers score lower.
    """

    def score(self, text: str) -> float:
        t = text.strip()
        if not t:
            return 0.0
        # Extract humanization level marker if present
        level = 0
        if "[humanized L" in t:
            try:
                part = t.split("[humanized L", 1)[1]
                level = int(part.split("]", 1)[0])
            except (ValueError, IndexError):
                level = 3
        # Formal academic cues inflate baseline AI score
        formal_hits = sum(
            1
            for cue in (
                "Furthermore",
                "Moreover",
                "Additionally",
                "Nevertheless",
                "Consequently",
                "Therefore",
                "In conclusion",
                "This dissertation",
                "The present",
            )
            if cue in t
        )
        base = 0.72 + min(0.20, formal_hits * 0.02)
        # Each humanization level drops score; high levels reach targets
        score = base - level * 0.07
        # Imperfections / lighter tone
        if level == 0 and formal_hits == 0:
            score = 0.45
        return float(max(0.05, min(0.99, score)))


class MockSimilarity:
    def cosine(self, a: str, b: str) -> float:
        if a.strip() == b.strip():
            return 1.0
        # Treat mock humanized variants as meaning-preserving
        if "[humanized L" in b or "[humanized L" in a:
            return 0.92
        return 0.88


def build_mock_humanizer(cfg: HumanizerConfig) -> SectionHumanizer:
    paraphraser = MockParaphraser()
    detector = MockDetector()
    similarity = MockSimilarity()
    gate = MeaningGate(
        similarity,
        nli=None,
        threshold=cfg.similarity_threshold,
        margin=cfg.similarity_margin,
        use_nli=False,
    )
    # Force no-NLI for mock path
    cfg = cfg.with_overrides(use_nli=False, progress=False)
    refiner = SectionRefiner(paraphraser, detector, gate, cfg)
    return SectionHumanizer(
        cfg,
        paraphraser=paraphraser,
        detector=detector,
        similarity=similarity,
        nli=None,
        meaning_gate=gate,
        refiner=refiner,
    )
