"""Rule-based human-like imperfection injection."""

from __future__ import annotations

import random
import re
from typing import Optional


IMPERFECTIONS = {
    "typo": {
        "common_typos": {
            "the": "teh",
            "and": "adn",
            "that": "taht",
            "with": "wiht",
            "for": "fro",
            "you": "yuo",
            "are": "aer",
            "have": "ahve",
            "this": "tihs",
            "they": "tehy",
        },
        "probability": 0.02,
    },
    "punctuation": {
        "extra_space": 0.03,
        "missing_comma": 0.02,
        "double_punctuation": 0.01,
    },
    "contractions": {
        "expand": 0.1,
        "contract": 0.1,
    },
    "case": {
        "random_lower": 0.005,
    },
}

_TRANSITION_COMMA = re.compile(
    r"\b(However|Therefore|Moreover|Furthermore|Additionally),(\s+)"
)

CONTRACTIONS_MAP = {
    "I'm": "I am",
    "I've": "I have",
    "I'll": "I will",
    "I'd": "I would",
    "you're": "you are",
    "you've": "you have",
    "you'll": "you will",
    "he's": "he is",
    "she's": "she is",
    "it's": "it is",
    "we're": "we are",
    "we've": "we have",
    "we'll": "we will",
    "they're": "they are",
    "they've": "they have",
    "they'll": "they will",
    "can't": "cannot",
    "won't": "will not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
}


def apply_typo(text: str, intensity: float, rng: random.Random) -> str:
    words = text.split()
    prob = IMPERFECTIONS["typo"]["probability"] * intensity
    typos = IMPERFECTIONS["typo"]["common_typos"]
    new_words = []
    for w in words:
        key = w.lower()
        if key in typos and rng.random() < prob:
            typo = typos[key]
            if w[:1].isupper():
                typo = typo.capitalize()
            new_words.append(typo)
        else:
            new_words.append(w)
    return " ".join(new_words)


def apply_punctuation_quirks(text: str, intensity: float, rng: random.Random) -> str:
    if rng.random() < IMPERFECTIONS["punctuation"]["extra_space"] * intensity:
        text = re.sub(r"([.,!?;:])", r" \1", text)
    if rng.random() < IMPERFECTIONS["punctuation"]["missing_comma"] * intensity:
        # Actually remove the comma after common transition words.
        text = _TRANSITION_COMMA.sub(r"\1\2", text)
    if rng.random() < IMPERFECTIONS["punctuation"]["double_punctuation"] * intensity:
        text = re.sub(r"\.$", r"..", text)
    return text


def apply_contractions(text: str, intensity: float, rng: random.Random) -> str:
    expand_map = CONTRACTIONS_MAP
    contract_map = {v: k for k, v in CONTRACTIONS_MAP.items()}
    words = text.split()
    new_words = []
    for w in words:
        # Strip trailing punctuation for matching, reattach after.
        match = re.match(r"^(\W*)(.*?)(\W*)$", w)
        if not match:
            new_words.append(w)
            continue
        prefix, core, suffix = match.groups()
        if core in expand_map and rng.random() < IMPERFECTIONS["contractions"]["expand"] * intensity:
            new_words.append(f"{prefix}{expand_map[core]}{suffix}")
        elif core in contract_map and rng.random() < IMPERFECTIONS["contractions"]["contract"] * intensity:
            new_words.append(f"{prefix}{contract_map[core]}{suffix}")
        else:
            new_words.append(w)
    return " ".join(new_words)


def apply_case_quirks(text: str, intensity: float, rng: random.Random) -> str:
    words = text.split()
    new_words = []
    for w in words:
        if w and w[0].isupper() and rng.random() < IMPERFECTIONS["case"]["random_lower"] * intensity:
            new_words.append(w.lower())
        else:
            new_words.append(w)
    return " ".join(new_words)


def add_imperfections(
    text: str,
    intensity: float = 0.5,
    *,
    seed: Optional[int] = None,
    rng: Optional[random.Random] = None,
) -> str:
    """Apply light rule-based imperfections without intending semantic change."""
    if not text or intensity <= 0:
        return text
    local_rng = rng if rng is not None else random.Random(seed)
    text = apply_typo(text, intensity, local_rng)
    text = apply_punctuation_quirks(text, intensity, local_rng)
    text = apply_contractions(text, intensity, local_rng)
    text = apply_case_quirks(text, intensity, local_rng)
    return text
