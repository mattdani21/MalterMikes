"""Command-line interface for Section Humanizer."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

from section_humanizer.config import Preset, config_from_args
from section_humanizer.pipeline.humanizer import SectionHumanizer

logger = logging.getLogger("section_humanizer")


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def _read_input(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    return Path(path).read_text(encoding="utf-8")


def _write_output(path: str, text: str) -> None:
    if path == "-":
        sys.stdout.write(text)
        if not text.endswith("\n"):
            sys.stdout.write("\n")
    else:
        Path(path).write_text(text, encoding="utf-8")
        logger.info("Output saved to %s", path)


def _build_config(args: argparse.Namespace):
    return config_from_args(
        preset=args.preset,
        intensity=args.intensity,
        max_attempts=args.max_attempts,
        similarity_threshold=args.similarity_threshold,
        use_nli=not args.no_nli,
        use_gpt2=args.use_gpt2,
        device=-1 if args.cpu else args.device,
        paraphraser_model=args.paraphraser_model,
        detector_model=args.detector_model,
        entailment_model=args.entailment_model,
        context_sentences_global=args.context_sentences_global,
        seed=args.seed,
        fast=args.fast,
        progress=not args.quiet,
    )


def cmd_humanize(args: argparse.Namespace) -> int:
    text = _read_input(args.input)
    if not text.strip():
        logger.error("Empty input.")
        return 1

    config = _build_config(args)
    humanizer = SectionHumanizer(config)
    result = humanizer.humanize_full_text(text, preset=args.preset)
    _write_output(args.output, result.text)

    if args.report:
        report_path = args.report
        Path(report_path).write_text(
            json.dumps(result.report.to_dict(), indent=2),
            encoding="utf-8",
        )
        logger.info("Report saved to %s", report_path)
    else:
        logger.info(
            "AI score: %.3f → %.3f (%d sections)",
            result.report.initial_ai_score or 0.0,
            result.report.final_ai_score or 0.0,
            len(result.report.sections),
        )
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    text = _read_input(args.input)
    if not text.strip():
        logger.error("Empty input.")
        return 1

    config = _build_config(args)
    humanizer = SectionHumanizer(config)
    score = humanizer.score(text)
    payload = {"ai_score": score, "chars": len(text), "words": len(text.split())}
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"AI score: {score:.4f}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        logger.error("Install API extras: pip install 'section-humanizer[api]'")
        return 1

    from section_humanizer.api.app import create_app

    config = _build_config(args)
    app = create_app(config)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--preset",
        choices=[p.value for p in Preset],
        default="standard",
        help="Strength preset (light / standard / enhanced)",
    )
    parser.add_argument("--intensity", type=float, default=None, help="Imperfection strength 0–1")
    parser.add_argument("--max-attempts", type=int, default=None, help="Max refinement attempts per section")
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=None,
        help="Cosine meaning-preservation threshold",
    )
    parser.add_argument("--no-nli", action="store_true", help="Disable NLI entailment check")
    parser.add_argument("--use-gpt2", action="store_true", help="Use GPT-2 instead of T5")
    parser.add_argument("--device", type=int, default=-1, help="GPU device index (-1 for CPU)")
    parser.add_argument("--cpu", action="store_true", help="Force CPU")
    parser.add_argument("--fast", action="store_true", help="Use lighter DistilBERT MNLI model")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (use negative to disable)")
    parser.add_argument("--paraphraser-model", default=None)
    parser.add_argument("--detector-model", default=None)
    parser.add_argument("--entailment-model", default=None)
    parser.add_argument("--context-sentences-global", type=int, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("-q", "--quiet", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="section-humanizer",
        description="Hierarchical Section-Aware Humanizer (local, no external API)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    humanize = sub.add_parser("humanize", help="Rewrite text to sound more human")
    humanize.add_argument("-i", "--input", required=True, help="Input file or '-' for stdin")
    humanize.add_argument("-o", "--output", default="-", help="Output file (default: stdout)")
    humanize.add_argument("--report", default=None, help="Write JSON report to this path")
    _add_model_args(humanize)
    humanize.set_defaults(func=cmd_humanize)

    score = sub.add_parser("score", help="Score AI-likelihood of text")
    score.add_argument("-i", "--input", required=True, help="Input file or '-' for stdin")
    score.add_argument("--json", action="store_true", help="Emit JSON")
    _add_model_args(score)
    score.set_defaults(func=cmd_score)

    serve = sub.add_parser("serve", help="Start local FastAPI server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    _add_model_args(serve)
    serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: Optional[list[str]] = None) -> None:
    # Backward-compatible flat flags: if first arg looks like -i, inject 'humanize'
    raw = list(argv) if argv is not None else sys.argv[1:]
    if raw and raw[0] not in {"humanize", "score", "serve", "-h", "--help"}:
        if raw[0].startswith("-"):
            raw = ["humanize"] + raw

    parser = build_parser()
    args = parser.parse_args(raw)

    # Normalize seed: negative means None
    if getattr(args, "seed", 42) is not None and args.seed < 0:
        args.seed = None

    _configure_logging(getattr(args, "verbose", False))
    code = args.func(args)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
