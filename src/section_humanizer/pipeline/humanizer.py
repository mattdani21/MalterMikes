"""Full-document SectionHumanizer orchestration."""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import List, Optional

from section_humanizer.config import HumanizerConfig
from section_humanizer.models.detector import AIDetector
from section_humanizer.models.device import set_seed
from section_humanizer.models.nli import NLIEntailment
from section_humanizer.models.paraphraser import Paraphraser
from section_humanizer.models.similarity import SimilarityScorer
from section_humanizer.pipeline.context import extract_key_sentences
from section_humanizer.pipeline.meaning_gate import MeaningGate
from section_humanizer.pipeline.refinement import SectionRefiner
from section_humanizer.pipeline.splitter import parse_document, reassemble
from section_humanizer.reporting import HumanizeReport, SectionReport

logger = logging.getLogger("section_humanizer")


@dataclass
class HumanizeResult:
    text: str
    report: HumanizeReport


class SectionHumanizer:
    """
    Hierarchical section-aware humanizer.

    Pipeline: global context → chapters → sections → refinement loop
    (AI score → paraphrase with context → meaning gate → pick lowest AI
    → imperfections → iterate).
    """

    def __init__(
        self,
        config: Optional[HumanizerConfig] = None,
        *,
        paraphraser: Optional[Paraphraser] = None,
        detector: Optional[AIDetector] = None,
        similarity: Optional[SimilarityScorer] = None,
        nli: Optional[NLIEntailment] = None,
        meaning_gate: Optional[MeaningGate] = None,
        refiner: Optional[SectionRefiner] = None,
    ):
        self.config = config or HumanizerConfig()
        set_seed(self.config.seed)
        self.rng = random.Random(self.config.seed)

        m = self.config.models
        self.paraphraser = paraphraser or Paraphraser(
            m.paraphraser_model,
            use_gpt2=m.use_gpt2,
            gpt2_model=m.gpt2_model,
            device=self.config.device,
            max_input_length=self.config.max_input_length,
            max_output_length=self.config.max_output_length,
        )
        self.detector = detector or AIDetector(
            m.detector_model,
            device=self.config.device,
            max_length=self.config.detector_max_length,
        )
        self.similarity = similarity or SimilarityScorer(
            m.similarity_model,
            device=self.config.device,
        )
        self.nli: Optional[NLIEntailment] = nli
        if self.nli is None and self.config.use_nli:
            self.nli = NLIEntailment(
                m.entailment_model,
                device=self.config.device,
                neutral_min_score=self.config.nli_neutral_min_score,
            )

        self.meaning_gate = meaning_gate or MeaningGate(
            self.similarity,
            nli=self.nli,
            threshold=self.config.similarity_threshold,
            margin=self.config.similarity_margin,
            use_nli=self.config.use_nli,
        )
        self.refiner = refiner or SectionRefiner(
            self.paraphraser,
            self.detector,
            self.meaning_gate,
            self.config,
            rng=self.rng,
        )

    def score(self, text: str) -> float:
        """Document-level AI likelihood score."""
        return self.detector.score(text)

    def humanize(self, text: str, *, preset: Optional[str] = None) -> HumanizeResult:
        return self.humanize_full_text(text, preset=preset)

    def humanize_full_text(
        self,
        text: str,
        *,
        preset: Optional[str] = None,
    ) -> HumanizeResult:
        if not text.strip():
            raise ValueError("Empty input text")

        cfg = self.config
        global_ctx = extract_key_sentences(text, cfg.context_sentences_global)
        logger.info("Global context: %s...", global_ctx[:80] if global_ctx else "(empty)")

        chapters = parse_document(text, sentence_chunk_size=cfg.sentence_chunk_size)
        section_map: dict[tuple[int, int], str] = {}
        prev_paragraphs: List[str] = []
        reports: List[SectionReport] = []

        initial_doc_score = self.detector.score(text)

        total_sections = sum(
            1 for ch in chapters for s in ch.sections if not s.is_blank
        )
        done = 0

        for chapter in chapters:
            if not chapter.text.strip():
                for section in chapter.sections:
                    section_map[(section.chapter_index, section.section_index)] = section.text
                continue

            chapter_ctx = extract_key_sentences(chapter.text, 1)
            logger.info(
                "Chapter %d/%d: %s...",
                chapter.index + 1,
                len(chapters),
                chapter_ctx[:80] if chapter_ctx else "(empty)",
            )

            for section in chapter.sections:
                key = (section.chapter_index, section.section_index)
                if section.is_blank:
                    section_map[key] = section.text
                    continue

                done += 1
                if cfg.progress:
                    logger.info(
                        "  Section %d/%d (chapter %d)...",
                        done,
                        total_sections,
                        chapter.index + 1,
                    )

                result = self.refiner.refine(
                    section.text,
                    global_ctx=global_ctx,
                    chapter_ctx=chapter_ctx,
                    prev_paragraphs=prev_paragraphs,
                )
                section_map[key] = result.text
                prev_paragraphs.append(result.text)
                if len(prev_paragraphs) > cfg.prev_paragraph_memory:
                    prev_paragraphs.pop(0)

                reports.append(
                    SectionReport(
                        chapter_index=section.chapter_index,
                        section_index=section.section_index,
                        original=section.text,
                        rewritten=result.text,
                        initial_ai_score=result.initial_ai_score,
                        final_ai_score=result.final_ai_score,
                        cosine=result.cosine,
                        attempts=result.attempts,
                        skipped=result.skipped,
                        meaning_failures=result.meaning_failures,
                    )
                )

        output = reassemble(chapters, section_map)
        final_doc_score = self.detector.score(output)

        report = HumanizeReport(
            initial_ai_score=initial_doc_score,
            final_ai_score=final_doc_score,
            sections=reports,
            preset=preset,
            intensity=cfg.intensity,
        )
        return HumanizeResult(text=output, report=report)
