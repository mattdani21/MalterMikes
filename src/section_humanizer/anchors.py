"""Lightweight factual anchor checks (numbers, acronyms, key phrases)."""

from __future__ import annotations

import re
from typing import Set


_NUMBER = re.compile(
    r"(?:"
    r"\d+(?:,\d{3})+(?:\.\d+)?|"  # 304,343
    r"\d+\.\d+%?|"  # 0.963 or 45%
    r"\d+%|"
    r"\d+(?:K|B|GiB|×|x)"
    r")"
)
_ACRONYM = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)?\b")
_MODEL_TOKEN = re.compile(r"\bLlama-[\w.-]+\b", re.IGNORECASE)


def extract_anchors(text: str) -> Set[str]:
    anchors: Set[str] = set()
    for m in _NUMBER.finditer(text):
        anchors.add(m.group(0).lower())
    for m in _ACRONYM.finditer(text):
        tok = m.group(0)
        if tok in {"AI", "GPU", "CPU", "KV"}:  # too generic alone is ok to keep
            anchors.add(tok)
        else:
            anchors.add(tok)
    for m in _MODEL_TOKEN.finditer(text):
        anchors.add(m.group(0))
    # Critical project-specific tokens
    for key in ("LBCA", "NIAH", "SWA", "Llama-3.2-3B"):
        if key.lower() in text.lower() or key in text:
            anchors.add(key)
    return anchors


def anchors_preserved(original: str, rewritten: str, *, min_recall: float = 0.75) -> bool:
    """Require most numeric/acronym anchors from the original to remain."""
    orig = extract_anchors(original)
    if not orig:
        return True
    rewritten_l = rewritten.lower()
    kept = 0
    for a in orig:
        if a.lower() in rewritten_l or a in rewritten:
            kept += 1
            continue
        # Allow "perfect" for 1.000
        if a in {"1.000", "1.0"} and "perfect" in rewritten_l:
            kept += 1
            continue
        # Allow "about X–Y%" style
        if a.endswith("%") and a.rstrip("%") in rewritten_l:
            kept += 1
            continue
    return (kept / len(orig)) >= min_recall
