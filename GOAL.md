# Goal

Ship a fully local, Walter Writes-class AI-text humanizer people can run themselves

## Roadmap

### M1 — CI foundation (none exists today)

- [ ] Add `.github/workflows/ci.yml`: install `.[dev]`, run `pytest` and `pytest -m agent` (mock mode, no model downloads) on push/PR
- [ ] Confirm the agent-test suites exit non-zero on gate failure (`scripts/run_agent_tests.py --mock --suite academic`), so CI can enforce suite targets
- [ ] Pin test paths/markers already in `pyproject.toml` ([tool.pytest.ini_options] testpaths=tests, markers slow/agent)

*Definition of done:* every push/PR runs unit + agent-mock tests green in CI.

### M2 — API server polish

- [ ] Audit `src/section_humanizer/api/app.py` against the README contract (`/health`, `/v1/humanize`, `/v1/score`, `/api/humanizer/` alias) with clear 4xx errors on bad input
- [ ] Add API coverage to the test suite (extend `tests/test_cli_api.py`) — request validation, preset handling, error paths
- [ ] Document `section-humanizer serve` usage (flags `--host/--port/--fast`) in README with curl examples already drafted there

*Definition of done:* the [api] extra serves a tested, documented HTTP API that a non-maintainer can run with one command.

### M3 — Packaging & distribution

- [ ] Fix `pyproject.toml` project URLs (currently point to `github.com/cursor/section-humanizer` — wrong owner/repo)
- [ ] Build sdist + wheel (`python -m build`) and verify `pip install section-humanizer` from a clean venv, including `[api]` and `[all]` extras
- [ ] Publish to PyPI (v1.0.0 or v1.0.1) so `pip install section-humanizer` works for everyone

*Definition of done:* a clean-environment `pip install section-humanizer` runs `section-humanizer humanize` and `section-humanizer serve` without touching the source tree.

### M4 — Eval vs Walter Writes, documented

- [ ] Run `scripts/eval_harness.py` with real models (`--fast`) on `examples/sample_essay.txt` and record mean AI-score delta, cosine retention, NLI pass rate, runtime
- [ ] Run `python scripts/run_agent_tests.py` (real mode) across all four suites and check targets (academic ≤ 0.25, essays ≤ 0.28, professional ≤ 0.30, creative ≤ 0.32)
- [ ] Publish a benchmark report (artifacts/ or README section) comparing against the Walter Writes-class bar

*Definition of done:* a reproducible benchmark report shows suite targets met with real models, plus honest numbers where they aren't.

### M5 — Docs & release

- [ ] README quickstart pass: install → CLI → API → eval, with the hardware notes (CPU `--fast --preset light`, first-run model downloads)
- [ ] Changelog + tag a v1.0.0 GitHub release with build artifacts and the benchmark report

*Definition of done:* v1.0.0 release with docs, artifacts, and a README a stranger can follow end-to-end.

## Notes

- Pipeline is complete in code (splitter → context → refinement loop → meaning gate → reassembly; CLI + API + agent-testing harness); the remaining work is hardening, distribution, and proof.
- No CI, no PyPI release, and no published benchmark exist yet — M1/M4/M5 are the credibility gap.
