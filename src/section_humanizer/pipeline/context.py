"""Hierarchical context extraction and prompt construction."""

from __future__ import annotations

import re
from typing import List, Sequence


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def extract_key_sentences(text: str, n: int) -> str:
    """Extract first n non-empty sentences as a simple extractive summary."""
    if n <= 0 or not text.strip():
        return ""
    sentences = _SENTENCE_SPLIT.split(text.strip())
    key: List[str] = []
    for sent in sentences:
        cleaned = sent.strip()
        if cleaned:
            key.append(cleaned)
        if len(key) >= n:
            break
    return " ".join(key)


def build_context_prompt(
    global_ctx: str,
    chapter_ctx: str,
    prev_paragraphs: Sequence[str],
    *,
    prev_count: int = 2,
) -> str:
    """Build hierarchical context prefix for the paraphraser."""
    parts: List[str] = []
    if global_ctx:
        parts.append(f"Context: {global_ctx}")
    if chapter_ctx:
        parts.append(f"Chapter: {chapter_ctx}")
    if prev_paragraphs:
        window = list(prev_paragraphs)[-prev_count:]
        prev = " ".join(p for p in window if p.strip())
        if prev:
            parts.append(f"Previous: {prev}")
    if parts:
        return " | ".join(parts) + " "
    return ""
