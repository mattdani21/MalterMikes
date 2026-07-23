"""Document splitting into chapters and sections."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Section:
    chapter_index: int
    section_index: int
    text: str
    is_blank: bool = False


@dataclass(frozen=True)
class Chapter:
    index: int
    text: str
    sections: List[Section]


def split_chapters(text: str) -> List[str]:
    """Split on double newlines (chapters / major blocks)."""
    return text.split("\n\n")


def split_sections(chapter: str) -> List[str]:
    """Split a chapter into sections on single newlines."""
    return chapter.split("\n")


def chunk_long_section(text: str, sentence_chunk_size: int) -> List[str]:
    """
    Split a long single-line section into sentence groups.

    Keeps short sections intact. Used so T5 can rewrite dense abstracts
    without truncating the whole block.
    """
    if sentence_chunk_size <= 0 or not text.strip():
        return [text]
    # Only chunk when the section is a long prose block
    words = text.split()
    if len(words) < 60:
        return [text]
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text.strip()) if s.strip()]
    if len(sentences) <= sentence_chunk_size:
        return [text]
    chunks: List[str] = []
    for i in range(0, len(sentences), sentence_chunk_size):
        chunks.append(" ".join(sentences[i : i + sentence_chunk_size]))
    return chunks


def parse_document(text: str, *, sentence_chunk_size: int = 0) -> List[Chapter]:
    chapters: List[Chapter] = []
    for chap_idx, chapter_text in enumerate(split_chapters(text)):
        sections: List[Section] = []
        sec_idx = 0
        for raw in split_sections(chapter_text):
            pieces = chunk_long_section(raw, sentence_chunk_size) if sentence_chunk_size else [raw]
            for piece in pieces:
                sections.append(
                    Section(
                        chapter_index=chap_idx,
                        section_index=sec_idx,
                        text=piece,
                        is_blank=not piece.strip(),
                    )
                )
                sec_idx += 1
        chapters.append(Chapter(index=chap_idx, text=chapter_text, sections=sections))
    return chapters


def reassemble(chapters: List[Chapter], section_texts: dict[tuple[int, int], str]) -> str:
    """Rebuild document from rewritten section map keyed by (chapter, section)."""
    chapter_strings: List[str] = []
    for chapter in chapters:
        # When sentence-chunking expanded one newline section into many,
        # join those chunks with spaces (prose) when they were split from one line.
        rewritten_sections = []
        for section in chapter.sections:
            key = (section.chapter_index, section.section_index)
            rewritten_sections.append(section_texts.get(key, section.text))
        # Heuristic: if original chapter had no single newlines (one block),
        # join with spaces; else preserve newlines between original breaks.
        if "\n" not in chapter.text:
            chapter_strings.append(" ".join(s for s in rewritten_sections if s.strip() or s == ""))
        else:
            # Re-group: original split_sections count vs expanded — join contiguous
            # non-blank chunks that came from expansion with spaces, blanks keep \n structure.
            # Simpler reliable approach: join all with space if chapter was single paragraph
            # with only sentence chunks; otherwise newline join.
            orig_lines = chapter.text.split("\n")
            if len(orig_lines) == 1:
                chapter_strings.append(" ".join(rewritten_sections))
            else:
                chapter_strings.append("\n".join(rewritten_sections))
    return "\n\n".join(chapter_strings)
