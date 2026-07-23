#!/usr/bin/env python3
"""
Chase a document until AI detection is below a target (default 10%).

Uses the hard Fakespot academic detector by default and the stealth ladder.

Example:
  python scripts/chase_detection.py \\
    --input suites/academic/lbca_abstract_target.txt \\
    --target 0.10 --no-nli
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from section_humanizer.agent_testing.agent import (
    STEALTH_STRATEGY_LADDER,
    DetectionMinimizationAgent,
)
from section_humanizer.config import HARD_DETECTOR_MODEL, config_from_args

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("chase")


def main() -> int:
    parser = argparse.ArgumentParser(description="Chase AI detection below a target")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="artifacts/agent_reports/lbca_humanized.txt")
    parser.add_argument("--report", default="artifacts/agent_reports/lbca_chase_report.json")
    parser.add_argument("--target", type=float, default=0.10)
    parser.add_argument("--min-cosine", type=float, default=0.80)
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument("--detector-model", default=HARD_DETECTOR_MODEL)
    parser.add_argument("--no-nli", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--device", type=int, default=-1)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    text = Path(args.input).read_text(encoding="utf-8")
    cfg = config_from_args(
        preset="stealth",
        detector_model=args.detector_model,
        use_nli=not args.no_nli,
        fast=args.fast,
        device=-1 if args.cpu else args.device,
        progress=True,
        seed=7,
    )
    cfg = cfg.with_overrides(
        target_ai_score=args.target,
        early_exit_ai_score=args.target,
        skip_if_ai_below=args.target,
        similarity_threshold=args.min_cosine,
    )

    agent = DetectionMinimizationAgent(
        cfg,
        strategy_ladder=STEALTH_STRATEGY_LADDER,
        reuse_humanizer=True,
    )
    result = agent.run_document(
        text,
        document_id=Path(args.input).stem,
        suite_id="chase",
        genre="dissertation",
        target_ai_score=args.target,
        min_cosine=args.min_cosine,
        max_iterations=args.max_iterations,
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(result.best_text, encoding="utf-8")
    report_path = Path(args.report)
    report_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    logger.info(
        "RESULT initial=%.4f final=%.4f target=%.4f reached=%s",
        result.initial_ai_score,
        result.final_ai_score,
        args.target,
        result.reached_target,
    )
    logger.info("Wrote %s", out)
    logger.info("Wrote %s", report_path)
    print(result.best_text)
    return 0 if result.final_ai_score <= args.target else 1


if __name__ == "__main__":
    raise SystemExit(main())
