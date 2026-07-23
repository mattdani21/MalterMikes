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
from section_humanizer.stylistic import apply_structural_humanization
from section_humanizer.anchors import anchors_preserved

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

    def _expand_candidates(
        self,
        paraphrases: Sequence[str],
        *,
        original: str,
        seed_text: str,
        attempt: int,
    ) -> List[str]:
        cfg = self.config
        out: List[str] = list(paraphrases)
        # Structural variants from original and from current seed
        if cfg.use_structural:
            for src in {original, seed_text}:
                for boost in (cfg.intensity, min(1.0, cfg.intensity + 0.25 + attempt * 0.05)):
                    out.append(
                        apply_structural_humanization(src, intensity=boost, rng=self.rng)
                    )
        # Light imperfections on best paraphrases
        for p in list(paraphrases)[:3]:
            out.append(add_imperfections(p, min(1.0, cfg.intensity + 0.2), rng=self.rng))
            if cfg.use_structural:
                stylized = apply_structural_humanization(
                    p, intensity=min(1.0, cfg.intensity + 0.3), rng=self.rng
                )
                out.append(add_imperfections(stylized, cfg.intensity, rng=self.rng))
        # Deduplicate while preserving order
        seen = set()
        unique: List[str] = []
        for c in out:
            key = c.strip()
            if key and key not in seen:
                seen.add(key)
                unique.append(c)
        return unique

    def refine(
        self,
        original_text: str,
        *,
        global_ctx: str,
        chapter_ctx: str,
        prev_paragraphs: Sequence[str],
    ) -> SectionRefinementResult:
        cfg = self.config
        target = cfg.target_ai_score if cfg.target_ai_score is not None else cfg.early_exit_ai_score
        initial_score = self.detector.score(original_text)
        logger.debug("Initial AI score: %.3f (target %.3f)", initial_score, target)

        if initial_score < cfg.skip_if_ai_below:
            if self.rng.random() < 0.5:
                out = add_imperfections(original_text, cfg.intensity, rng=self.rng)
            else:
                out = original_text
            if cfg.use_structural and initial_score >= target:
                out = apply_structural_humanization(out, cfg.intensity, rng=self.rng)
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
            seed_text = (
                current_best
                if (cfg.rewrite_from_best and attempt > 0 and current_best != original_text)
                else original_text
            )

            paraphrases = self.paraphraser.paraphrase(
                seed_text,
                context=context,
                num_return_sequences=num_candidates,
            )
            candidates = self._expand_candidates(
                paraphrases,
                original=original_text,
                seed_text=seed_text,
                attempt=attempt,
            )
            if original_text not in candidates:
                candidates.append(original_text)
            if current_best not in candidates:
                candidates.append(current_best)

            valid: List[tuple[str, float, float]] = []
            for cand in candidates:
                gate = self.meaning_gate.evaluate(original_text, cand)
                last_cosine = gate.cosine
                if not gate.accepted:
                    meaning_failures += 1
                    continue
                if not anchors_preserved(original_text, cand, min_recall=0.70):
                    meaning_failures += 1
                    continue
                ai_score = self.detector.score(cand)
                valid.append((cand, ai_score, gate.cosine))

            if not valid:
                fallback = apply_structural_humanization(
                    original_text, intensity=1.0, rng=self.rng
                )
                fallback = add_imperfections(fallback, intensity=1.0, rng=self.rng)
                if self.meaning_gate.preserved(original_text, fallback):
                    current_best = fallback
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

            if attempt > 0:
                intensity = min(1.0, cfg.intensity + attempt * 0.08)
                variant = current_best
                if cfg.use_structural:
                    variant = apply_structural_humanization(variant, intensity, rng=self.rng)
                variant = add_imperfections(variant, intensity, rng=self.rng)
                if self.meaning_gate.preserved(original_text, variant):
                    v_score = self.detector.score(variant)
                    if v_score < best_score:
                        current_best = variant
                        best_score = v_score

            if best_score <= target and self.meaning_gate.preserved(original_text, current_best):
                break

        if best_score > min(cfg.final_imperfection_ai_threshold, target + 0.05):
            imperfect = current_best
            if cfg.use_structural:
                imperfect = apply_structural_humanization(imperfect, intensity=1.0, rng=self.rng)
            imperfect = add_imperfections(imperfect, intensity=1.0, rng=self.rng)
            if self.meaning_gate.preserved(original_text, imperfect):
                score = self.detector.score(imperfect)
                if score < best_score:
                    current_best = imperfect
                    best_score = score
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
