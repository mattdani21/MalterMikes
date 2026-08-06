# State

## Current state

- **Full pipeline implemented** in `src/section_humanizer/`: global context extractive summary (`pipeline/context.py`), chapter/section splitter (`pipeline/splitter.py`), refinement loop (`pipeline/refinement.py`), meaning gate with cosine + optional MNLI (`pipeline/meaning_gate.py`, `models/nli.py`, `models/similarity.py`), AI detector + paraphraser (`models/`), imperfections injection (`imperfections.py`), reassembly + JSON report (`reporting.py`).
- **CLI + HTTP API both exist:** `section-humanizer` console script (`cli.py`, `__main__.py`); FastAPI server in `api/app.py` behind the `[api]` extra.
- **Agent-testing harness shipped:** `scripts/run_agent_tests.py` + `src/section_humanizer/agent_testing/` with 4 suites (academic/essays/professional/creative, `suites/registry.json`), strategy ladder light→max_push, gate exits non-zero (CI-friendly), reports to `artifacts/agent_reports/`.
- **Tests exist:** 7 files in `tests/` (cli/api, imperfections, meaning gate, refinement loop, splitter/context, agent testing, slow real-model integration). Commands documented in README: `pytest`, `pytest -m agent`, `RUN_SLOW_TESTS=1 pytest -m slow`.
- **Eval harness exists:** `scripts/eval_harness.py` (mock or real models) reporting AI-score delta, cosine retention, NLI pass rate, runtime.
- Single commit history (init + "Section-Aware Humanizer: local Walter Writes–class NLP pipeline (#1)") — one big landed feature.

## Broken / incomplete

- **No CI:** no `.github/` directory — nothing runs tests on push/PR despite a CI-friendly harness.
- **No release:** version 1.0.0 in `pyproject.toml` but never published (no PyPI entry, no GitHub release/tag).
- **Broken metadata:** `pyproject.toml` `[project.urls]` point to `https://github.com/cursor/section-humanizer` — wrong owner/repo (should be mattdani21/MalterMikes).
- **No published benchmark:** suite targets (academic ≤ 0.25 etc.) are claimed in README but there is no committed eval report against real models.
- Slow integration tests are opt-in (`RUN_SLOW_TESTS=1`) and download real weights on first run.

## Blockers

- Real-model runs require several hundred MB of weights (paraphraser, detector, MiniLM, roberta-large-mnli) — CPU-only machines need `--fast --preset light`; not a code blocker but a hardware constraint for CI/eval.
- Ownership ambiguity on distribution: `project.urls` reference a different GitHub org, which must be fixed before release.

## Test command

```bash
pytest                    # unit tests
pytest -m agent           # agent-testing suite tests (mock)
RUN_SLOW_TESTS=1 pytest -m slow   # optional real-model smoke
python scripts/run_agent_tests.py --mock --suite academic   # suite gate check
```

## Run command

```bash
# CLI humanize
section-humanizer humanize -i examples/sample_essay.txt -o out.txt --preset standard

# HTTP API (needs [api] extra)
section-humanizer serve --host 127.0.0.1 --port 8080 --fast

# Eval harness (mock, no downloads)
python scripts/eval_harness.py --input examples/sample_essay.txt --mock --json
```
