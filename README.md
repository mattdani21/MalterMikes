# Section-Aware Humanizer

A **fully local** hierarchical AI-text humanizer designed as an NLP development benchmark in the spirit of tools like Walter Writes — without sending data to any external API.

It implements the full pipeline:

1. **Global context** — extractive summary from the first N sentences  
2. **Chapter split** — double-newline blocks  
3. **Section refinement loop** — AI score → paraphrase with context → meaning gate → lowest AI score → imperfections  
4. **Meaning gate** — MiniLM cosine + optional MNLI entailment for borderline cases  
5. **Reassembly** — chapters and sections restored

```
Input document
    → global context
    → chapters
        → chapter context
        → sections
            → refinement loop (AI score / paraphrase / cosine+NLI / imperfections)
    → reassembled document + JSON report
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[api,dev]"
```

Requires Python 3.10+, PyTorch, and Hugging Face Transformers. Models download on first use and then run offline.

## CLI

```bash
# Humanize a file
section-humanizer humanize -i examples/sample_essay.txt -o out.txt --preset standard

# Flat flags also work (defaults to humanize)
section-humanizer -i draft.txt -o human.txt --intensity 0.8 --max-attempts 7

# JSON per-section report
section-humanizer humanize -i draft.txt -o out.txt --report report.json

# Score AI-likelihood only
section-humanizer score -i out.txt --json

# Local HTTP API
section-humanizer serve --host 127.0.0.1 --port 8080 --fast

# Iterative agent testing (drive AI detection down across suites)
section-humanizer agent-test --mock --suite academic
section-humanizer agent-test --mock --all-suites --out artifacts/agent_reports
section-humanizer agent-test --mock --genre dissertation --write-rewrites
```

### Agent testing suites

Each suite run escalates a strategy ladder (`light` → `standard` → `enhanced` → `enhanced_plus` → `max_push`).  
**Every iteration’s goal is a lower AI-detection score** while keeping meaning (cosine ≥ suite minimum).

| Suite | Focus | Target AI score |
|-------|--------|-----------------|
| `academic` (**primary**) | Dissertations, thesis abstract, research proposal | ≤ 0.25 |
| `essays` | Argumentative essays | ≤ 0.28 |
| `professional` | Memos / product briefs | ≤ 0.30 |
| `creative` | Narrative prose | ≤ 0.32 |

```bash
# List suites
section-humanizer agent-test --list-suites

# Academic-only (includes 3 dissertation chapters)
python scripts/run_agent_tests.py --mock --suite academic

# Dissertation genre filter
python scripts/run_agent_tests.py --mock --genre dissertation --json-only
```

Reports land in `artifacts/agent_reports/agent_report.json` and `.md`. Exit code is non-zero if suite gates fail (CI-friendly).

### Hard goal: sub-10% detection (LBCA abstract)

Default detector is now `fakespot-ai/roberta-base-ai-text-detection-v1` (harder on academic prose). Chase a document until AI score ≤ 10%:

```bash
python scripts/chase_detection.py \
  --input suites/academic/lbca_abstract_target.txt \
  --target 0.10 --no-nli --cpu
```

Verified run: **99.9% → 2.5%** AI on Fakespot while keeping cosine ≈ 0.94–0.96. Use `--preset stealth` for the same target profile in the main CLI.

### Presets

| Preset | Intensity | Max attempts | Early-exit AI score |
|--------|-----------|--------------|---------------------|
| `light` | 0.3 | 3 | 0.35 |
| `standard` | 0.5 | 5 | 0.25 |
| `enhanced` | 0.8 | 7 | 0.20 |

### Useful flags

| Flag | Meaning |
|------|---------|
| `--fast` | Use DistilBERT MNLI instead of `roberta-large-mnli` |
| `--no-nli` | Cosine-only meaning gate |
| `--use-gpt2` | GPT-2 paraphraser instead of T5 |
| `--cpu` / `--device N` | Device selection |
| `--seed N` | Deterministic imperfections (`-1` to disable) |

## HTTP API

```bash
curl -s http://127.0.0.1:8080/health

curl -s -X POST http://127.0.0.1:8080/v1/humanize \
  -H 'Content-Type: application/json' \
  -d '{"content":"AI wrote this paragraph about climate policy.","preset":"standard"}'

curl -s -X POST http://127.0.0.1:8080/v1/score \
  -H 'Content-Type: application/json' \
  -d '{"content":"Some text to score."}'
```

Also exposes `POST /api/humanizer/` as a convenience alias.

## Models (all local)

| Component | Default model | Role |
|-----------|---------------|------|
| Paraphraser | `humarin/chatgpt_paraphraser_on_T5_base` | Candidate rewrites |
| AI detector | `Hello-SimpleAI/chatgpt-detector-roberta` | AI-likelihood score |
| Similarity | `sentence-transformers/all-MiniLM-L6-v2` | Fast meaning filter |
| NLI | `roberta-large-mnli` (`--fast` → DistilBERT MNLI) | Borderline entailment |
| Optional | `gpt2` | Alternate paraphraser |

## Python API

```python
from section_humanizer import SectionHumanizer, config_from_args

cfg = config_from_args(preset="standard", fast=True)
humanizer = SectionHumanizer(cfg)
result = humanizer.humanize("Your AI draft goes here.")
print(result.text)
print(result.report.to_dict())
```

## Meaning gate

- Accept if cosine ≥ `similarity_threshold` (default 0.90)
- Else if cosine ≥ `threshold - margin` **and** NLI is entailment (or strong neutral), accept
- Otherwise reject — heavily drifted text is never rescued by NLI alone

## Eval harness

```bash
# Mocked (no model download)
python scripts/eval_harness.py --input examples/sample_essay.txt --mock --json

# Real models (downloads on first run)
python scripts/eval_harness.py --input examples/sample_essay.txt --fast --json
```

## Tests

```bash
pytest
pytest -m agent          # agent-testing suite tests
# Optional real-model smoke:
RUN_SLOW_TESTS=1 pytest -m slow
```

## Hardware notes

- **CPU**: use `--fast --preset light`; first run downloads several hundred MB of weights
- **GPU**: pass `--device 0` for CUDA
- All inference stays on-machine after download; no telemetry, no cloud LLM calls

## Ethics / intent

This project is an **NLP engineering benchmark**: hierarchical context, constrained decoding loops, and semantic verification. Use it to study meaning preservation and detection metrics — not to misrepresent authorship in academic or professional settings where disclosure is required.

## License

MIT
