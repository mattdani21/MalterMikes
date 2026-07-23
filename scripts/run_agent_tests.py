#!/usr/bin/env python3
"""
Run iterative agent test suites (AI-detection minimization).

Examples:
  python scripts/run_agent_tests.py --mock --suite academic
  python scripts/run_agent_tests.py --mock --all --out artifacts/agent_reports
  python scripts/run_agent_tests.py --genre dissertation --mock
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from section_humanizer.agent_testing.mocks import build_mock_humanizer
from section_humanizer.agent_testing.runner import (
    AgentTestRunner,
    render_markdown_summary,
    write_report,
)
from section_humanizer.agent_testing.suites import list_suite_summaries
from section_humanizer.config import config_from_args


def main() -> int:
    parser = argparse.ArgumentParser(description="Iterative agent testing suites")
    parser.add_argument("--suite", action="append", dest="suites", help="Suite id (repeatable)")
    parser.add_argument("--all", action="store_true", help="Run all suites in registry")
    parser.add_argument("--genre", action="append", dest="genres", help="Filter docs by genre")
    parser.add_argument("--list", action="store_true", help="List suites and exit")
    parser.add_argument("--mock", action="store_true", help="Use mock models (no download)")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--no-nli", action="store_true")
    parser.add_argument("--device", type=int, default=-1)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--gate-failure-rate", type=float, default=0.0)
    parser.add_argument("--min-score-delta", type=float, default=0.05)
    parser.add_argument("--suites-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("artifacts/agent_reports"))
    parser.add_argument("--write-rewrites", action="store_true")
    parser.add_argument("--json-only", action="store_true")
    args = parser.parse_args()

    root = args.suites_root or (ROOT / "suites")
    if args.list:
        for row in list_suite_summaries(root):
            print(
                f"{row['id']:14} pri={row['priority']} docs={row['documents']} "
                f"target={row['target_ai_score']} genres={','.join(row['genres'])}"
            )
        return 0

    suite_ids = None if args.all or not args.suites else args.suites
    cfg = config_from_args(
        preset="standard",
        fast=args.fast,
        use_nli=not args.no_nli and not args.mock,
        device=-1 if args.cpu else args.device,
        progress=False,
    )

    factory = build_mock_humanizer if args.mock else None
    runner = AgentTestRunner(
        cfg,
        suites_root=root,
        humanizer_factory=factory,
        mock=args.mock,
        write_rewrites=args.write_rewrites,
        output_dir=args.out,
    )
    summary = runner.run(
        suite_ids=suite_ids,
        genres=args.genres,
        max_iterations=args.max_iterations,
        gate_failure_rate=args.gate_failure_rate,
        min_score_delta=args.min_score_delta,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    json_path = args.out / "agent_report.json"
    md_path = args.out / "agent_report.md"
    write_report(summary, json_path)
    md_path.write_text(render_markdown_summary(summary), encoding="utf-8")

    if args.json_only:
        print(json_path.read_text(encoding="utf-8"))
    else:
        print(render_markdown_summary(summary))
        print(f"\nWrote {json_path}")
        print(f"Wrote {md_path}")

    # Exit nonzero if gates fail (useful in CI)
    return 0 if summary.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
