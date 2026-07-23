"""Document splitting into chapters and sections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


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


def parse_document(text: str) -> List[Chapter]:
    chapters: List[Chapter] = []
    for chap_idx, chapter_text in enumerate(split_chapters(text)):
        sections: List[Section] = []
        for sec_idx, section_text in enumerate(split_sections(chapter_text)):
            sections.append(
                Section(
                    chapter_index=chap_idx,
                    section_index=sec_idx,
                    text=section_text,
                    is_blank=not section_text.strip(),
                )
            )
        chapters.append(Chapter(index=chap_idx, text=chapter_text, sections=sections))
    return chapters


def reassemble(chapters: List[Chapter], section_texts: dict[tuple[int, int], str]) -> str:
    """Rebuild document from rewritten section map keyed by (chapter, section)."""
    chapter_strings: List[str] = []
    for chapter in chapters:
        rewritten_sections = []
        for section in chapter.sections:
            key = (section.chapter_index, section.section_index)
            rewritten_sections.append(section_texts.get(key, section.text))
        chapter_strings.append("\n".join(rewritten_sections))
    return "\n\n".join(chapter_strings)
