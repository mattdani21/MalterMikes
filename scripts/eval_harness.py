#!/usr/bin/env python3
"""
Evaluation harness for Section Humanizer.

Reports mean AI-score delta, cosine retention, NLI pass rate, and runtime.

Usage:
  python scripts/eval_harness.py --input examples/sample_essay.txt --mock
  python scripts/eval_harness.py --input examples/sample_essay.txt --fast   # real models
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Allow running without install
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from section_humanizer.config import config_from_args
from section_humanizer.pipeline.humanizer import SectionHumanizer
from section_humanizer.pipeline.meaning_gate import MeaningGate
from section_humanizer.pipeline.refinement import SectionRefiner


class _MockParaphraser:
    def paraphrase(self, text, *, context="", num_return_sequences=5, **kwargs):
        return [f"A more natural take: {text}", text]


class _MockDetector:
    def score(self, text: str) -> float:
        if text.startswith("A more natural"):
            return 0.18
        return 0.75


class _MockSimilarity:
    def cosine(self, a: str, b: str) -> float:
        return 1.0 if a == b else 0.93


def build_mock_humanizer(cfg):
    paraphraser = _MockParaphraser()
    detector = _MockDetector()
    similarity = _MockSimilarity()
    gate = MeaningGate(similarity, use_nli=False, threshold=cfg.similarity_threshold)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Section Humanizer eval harness")
    parser.add_argument("--input", required=True)
    parser.add_argument("--preset", default="standard")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Use mocked models (no download)")
    parser.add_argument("--no-nli", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    text = Path(args.input).read_text(encoding="utf-8")
    cfg = config_from_args(
        preset=args.preset,
        fast=args.fast,
        use_nli=not args.no_nli and not args.mock,
        progress=False,
    )

    humanizer = build_mock_humanizer(cfg) if args.mock else SectionHumanizer(cfg)

    t0 = time.perf_counter()
    result = humanizer.humanize_full_text(text, preset=args.preset)
    elapsed = time.perf_counter() - t0

    sections = result.report.sections
    cosines = [s.cosine for s in sections if s.cosine is not None]
    nli_pass = sum(1 for s in sections if (s.cosine or 0) >= cfg.similarity_threshold - cfg.similarity_margin)
    metrics = {
        "input": args.input,
        "preset": args.preset,
        "mock": args.mock,
        "elapsed_sec": round(elapsed, 3),
        "sections": len(sections),
        "sec_per_section": round(elapsed / max(len(sections), 1), 3),
        "initial_ai_score": result.report.initial_ai_score,
        "final_ai_score": result.report.final_ai_score,
        "ai_score_delta": (
            None
            if result.report.initial_ai_score is None or result.report.final_ai_score is None
            else round(result.report.initial_ai_score - result.report.final_ai_score, 4)
        ),
        "mean_cosine": round(sum(cosines) / len(cosines), 4) if cosines else None,
        "meaning_borderline_ok_rate": round(nli_pass / max(len(sections), 1), 4),
        "output_chars": len(result.text),
    }

    if args.json:
        print(json.dumps(metrics, indent=2))
    else:
        print("Section Humanizer Eval")
        print("-" * 40)
        for k, v in metrics.items():
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
