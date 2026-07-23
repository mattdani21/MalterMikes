"""Structural / stylistic transforms that disrupt AI-detectable uniformity.

These operate without an LLM: vary sentence rhythm (burstiness), thin stock
academic transitions, mix clause openings, and lightly hedge claims—while
aiming to keep factual content intact for the meaning gate.
"""

from __future__ import annotations

import random
import re
from typing import List, Optional, Sequence


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

# Stock transitions detectors often associate with LLM prose
_LEADING_TRANSITIONS = re.compile(
    r"^\s*(?:Furthermore|Moreover|Additionally|Nevertheless|Consequently|"
    r"Therefore|However|In particular|In conclusion|In summary|Overall|"
    r"Notably|Importantly|Specifically|Thus|Hence|As a result|"
    r"On the other hand|In contrast|For example|For instance),"
    r"\s*",
    re.IGNORECASE,
)

_TRANSITION_MID = re.compile(
    r"\b(?:furthermore|moreover|additionally|nevertheless|consequently|"
    r"therefore|in particular|notably|importantly|specifically)\b,?\s*",
    re.IGNORECASE,
)

_HEDGES = [
    "arguably",
    "to some extent",
    "in this setting",
    "on the evidence here",
    "at least for this probe",
]

_OPENERS = [
    "Still,",
    "That said,",
    "In practice,",
    "Put simply,",
    "From there,",
    "On balance,",
]


def split_sentences(text: str) -> List[str]:
    parts = _SENTENCE_SPLIT.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def join_sentences(sentences: Sequence[str]) -> str:
    return " ".join(s.strip() for s in sentences if s.strip())


def strip_stock_transitions(sentence: str, rng: random.Random, intensity: float) -> str:
    s = sentence
    if rng.random() < min(1.0, 0.55 + 0.4 * intensity):
        s = _LEADING_TRANSITIONS.sub("", s)
        if s and s[0].islower():
            s = s[0].upper() + s[1:]
    if rng.random() < 0.35 * intensity:
        s = _TRANSITION_MID.sub("", s)
        s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def maybe_split_long_sentence(sentence: str, rng: random.Random, intensity: float) -> List[str]:
    """Break long compound sentences on ';', ' — ', or ', and ' to raise burstiness."""
    words = sentence.split()
    if len(words) < 28 or rng.random() > 0.45 * intensity:
        return [sentence]

    for sep in ["; ", " — ", " – ", ", and ", ", while ", ", whereas "]:
        if sep in sentence:
            left, right = sentence.split(sep, 1)
            right = right.strip()
            if right and right[0].islower():
                right = right[0].upper() + right[1:]
            if not left.endswith((".", "!", "?")):
                left = left.rstrip(",;:") + "."
            return [left.strip(), right.strip()]
    # Fallback: split near midpoint on a comma
    if ", " in sentence and len(words) > 32:
        mid = len(sentence) // 2
        idx = sentence.find(", ", mid - 40, mid + 40)
        if idx > 0:
            left = sentence[:idx].rstrip(",;:") + "."
            right = sentence[idx + 2 :].strip()
            if right and right[0].islower():
                right = right[0].upper() + right[1:]
            return [left, right]
    return [sentence]


def maybe_merge_short_pair(a: str, b: str, rng: random.Random, intensity: float) -> Optional[str]:
    if len(a.split()) > 14 or len(b.split()) > 16:
        return None
    if rng.random() > 0.35 * intensity:
        return None
    b_body = b[0].lower() + b[1:] if b and b[0].isupper() else b
    glue = rng.choice([" and ", " — ", "; "])
    merged = a.rstrip(".!?") + glue + b_body
    if not merged.endswith((".", "!", "?")):
        merged += "."
    return merged


def inject_opener(sentence: str, rng: random.Random, intensity: float) -> str:
    if rng.random() > 0.22 * intensity:
        return sentence
    if _LEADING_TRANSITIONS.match(sentence):
        return sentence
    if any(sentence.startswith(o) for o in _OPENERS):
        return sentence
    # Avoid stacking if already starts with a casual discourse marker
    if re.match(r"^(Still|That said|In practice|Put simply|From there|On balance)\b", sentence):
        return sentence
    opener = rng.choice(_OPENERS)
    body = sentence[0].lower() + sentence[1:] if sentence and sentence[0].isupper() else sentence
    return f"{opener} {body}"


def inject_hedge(sentence: str, rng: random.Random, intensity: float) -> str:
    if rng.random() > 0.18 * intensity:
        return sentence
    if any(h in sentence.lower() for h in _HEDGES):
        return sentence
    hedge = rng.choice(_HEDGES)
    words = sentence.split()
    if len(words) < 6:
        return sentence
    insert_at = min(len(words) - 2, max(2, len(words) // 3))
    words.insert(insert_at, hedge)
    return " ".join(words)


def vary_number_formatting(text: str, rng: random.Random, intensity: float) -> str:
    """Occasionally rewrite tidy decimals / ratios into slightly more human forms."""
    if rng.random() > 0.4 * intensity:
        return text

    def _pct_range(m: re.Match) -> str:
        a, b = m.group(1), m.group(2)
        if rng.random() < 0.5:
            return f"about {a}–{b}%"
        return m.group(0)

    text = re.sub(r"\b(\d{1,2})–(\d{1,2})%", _pct_range, text)

    def _acc(m: re.Match) -> str:
        val = m.group(0)
        if val in {"1.000", "0.000"} and rng.random() < 0.6:
            return "perfect" if val == "1.000" else val
        if rng.random() < 0.4:
            try:
                f = float(val)
                return f"~{f:.2f}" if f < 1 else val
            except ValueError:
                return val
        return val

    text = re.sub(r"\b0\.\d{3}\b|\b1\.000\b", _acc, text)
    return text


def apply_structural_humanization(
    text: str,
    intensity: float = 0.8,
    *,
    seed: Optional[int] = None,
    rng: Optional[random.Random] = None,
) -> str:
    """Apply burstiness + transition thinning + light hedges."""
    if not text.strip() or intensity <= 0:
        return text
    local = rng if rng is not None else random.Random(seed)
    sentences = split_sentences(text)
    rebuilt: List[str] = []

    i = 0
    while i < len(sentences):
        s = strip_stock_transitions(sentences[i], local, intensity)
        chunks = maybe_split_long_sentence(s, local, intensity)
        for j, chunk in enumerate(chunks):
            chunk = inject_opener(chunk, local, intensity) if j == 0 and local.random() < 0.5 else chunk
            chunk = inject_hedge(chunk, local, intensity)
            rebuilt.append(chunk)
        # Maybe merge with next original sentence if both short
        if (
            len(chunks) == 1
            and i + 1 < len(sentences)
            and len(rebuilt[-1].split()) < 12
        ):
            nxt = strip_stock_transitions(sentences[i + 1], local, intensity)
            merged = maybe_merge_short_pair(rebuilt[-1], nxt, local, intensity)
            if merged:
                rebuilt[-1] = merged
                i += 2
                continue
        i += 1

    out = join_sentences(rebuilt)
    out = vary_number_formatting(out, local, intensity)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out
