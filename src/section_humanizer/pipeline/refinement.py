"""Per-section refinement loop: paraphrase, meaning gate, AI-score minimization."""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence

from section_humanizer.config import HumanizerConfig
from section_humanizer.imperfections import add_imperfections
from section_humanizer.models.detector import AIDetector
from section_humanizer.models.paraphraser import Paraphraser
from section_humanizer.pipeline.context import build_context_prompt
from section_humanizer.pipeline.meaning_gate import MeaningGate

logger = logging.getLogger("section_humanizer")


@dataclass
class SectionRefinementResult:
    text: str
    initial_ai_score: float
    final_ai_score: float
    attempts: int
    skipped: bool
    meaning_failures: int
    cosine: Optional[float]


class SectionRefiner:
    def __init__(
        self,
        paraphraser: Paraphraser,
        detector: AIDetector,
        meaning_gate: MeaningGate,
        config: HumanizerConfig,
        *,
        rng: Optional[random.Random] = None,
    ):
        self.paraphraser = paraphraser
        self.detector = detector
        self.meaning_gate = meaning_gate
        self.config = config
        self.rng = rng or random.Random(config.seed)

    def refine(
        self,
        original_text: str,
        *,
        global_ctx: str,
        chapter_ctx: str,
        prev_paragraphs: Sequence[str],
    ) -> SectionRefinementResult:
        cfg = self.config
        initial_score = self.detector.score(original_text)
        logger.debug("Initial AI score: %.3f", initial_score)

        # Early exit if already human-sounding
        if initial_score < cfg.skip_if_ai_below:
            if self.rng.random() < 0.5:
                out = add_imperfections(original_text, cfg.intensity, rng=self.rng)
            else:
                out = original_text
            gate = self.meaning_gate.evaluate(original_text, out)
            return SectionRefinementResult(
                text=out,
                initial_ai_score=initial_score,
                final_ai_score=self.detector.score(out) if out != original_text else initial_score,
                attempts=0,
                skipped=True,
                meaning_failures=0,
                cosine=gate.cosine if out != original_text else 1.0,
            )

        context = build_context_prompt(
            global_ctx,
            chapter_ctx,
            prev_paragraphs,
            prev_count=cfg.prev_paragraph_prompt,
        )

        current_best = original_text
        best_score = initial_score
        meaning_failures = 0
        last_cosine: Optional[float] = None
        attempts_used = 0

        for attempt in range(cfg.max_attempts):
            attempts_used = attempt + 1
            num_candidates = cfg.base_candidates + attempt * cfg.candidate_growth

            candidates = self.paraphraser.paraphrase(
                original_text,
                context=context,
                num_return_sequences=num_candidates,
            )
            if original_text not in candidates:
                candidates = list(candidates) + [original_text]

            valid: List[tuple[str, float, float]] = []  # text, ai_score, cosine
            for cand in candidates:
                gate = self.meaning_gate.evaluate(original_text, cand)
                last_cosine = gate.cosine
                if not gate.accepted:
                    meaning_failures += 1
                    continue
                ai_score = self.detector.score(cand)
                valid.append((cand, ai_score, gate.cosine))

            if not valid:
                # No meaning-preserving candidate — fall back to imperfect original
                current_best = add_imperfections(original_text, intensity=1.0, rng=self.rng)
                best_score = self.detector.score(current_best)
                last_cosine = self.meaning_gate.evaluate(original_text, current_best).cosine
                break

            valid.sort(key=lambda x: x[1])
            best_candidate, candidate_score, cosine = valid[0]
            last_cosine = cosine

            if candidate_score < best_score:
                current_best = best_candidate
                best_score = candidate_score
                logger.debug("Attempt %d: AI score improved to %.3f", attempt + 1, best_score)

            # Apply imperfections with increasing intensity after early attempts
            if attempt > 1:
                intensity = min(1.0, cfg.intensity + attempt * 0.1)
                imperfect = add_imperfections(current_best, intensity, rng=self.rng)
                if self.meaning_gate.preserved(original_text, imperfect):
                    current_best = imperfect
                    best_score = self.detector.score(current_best)

            if best_score < cfg.early_exit_ai_score and self.meaning_gate.preserved(
                original_text, current_best
            ):
                break

        if best_score > cfg.final_imperfection_ai_threshold:
            imperfect = add_imperfections(current_best, intensity=1.0, rng=self.rng)
            if self.meaning_gate.preserved(original_text, imperfect):
                current_best = imperfect
                best_score = self.detector.score(current_best)
                last_cosine = self.meaning_gate.evaluate(original_text, current_best).cosine

        return SectionRefinementResult(
            text=current_best,
            initial_ai_score=initial_score,
            final_ai_score=best_score,
            attempts=attempts_used,
            skipped=False,
            meaning_failures=meaning_failures,
            cosine=last_cosine,
        )
