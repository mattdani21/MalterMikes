"""Tests for document splitting and hierarchical context."""

from section_humanizer.pipeline.context import build_context_prompt, extract_key_sentences
from section_humanizer.pipeline.splitter import parse_document, reassemble


def test_extract_key_sentences():
    text = "First sentence. Second sentence! Third one? Fourth."
    assert extract_key_sentences(text, 2) == "First sentence. Second sentence!"
    assert extract_key_sentences(text, 1) == "First sentence."
    assert extract_key_sentences("   ", 2) == ""


def test_build_context_prompt():
    prompt = build_context_prompt(
        "Global idea.",
        "Chapter idea.",
        ["Prev one.", "Prev two.", "Prev three."],
        prev_count=2,
    )
    assert "Context: Global idea." in prompt
    assert "Chapter: Chapter idea." in prompt
    assert "Previous: Prev two. Prev three." in prompt
    assert prompt.endswith(" ")


def test_parse_and_reassemble_roundtrip():
    text = "A1\nA2\n\nB1\n\nC1"
    chapters = parse_document(text)
    assert len(chapters) == 3
    assert len(chapters[0].sections) == 2
    assert chapters[1].sections[0].text == "B1"

    rewritten = {
        (0, 0): "A1x",
        (0, 1): "A2x",
        (1, 0): "B1x",
        (2, 0): "C1x",
    }
    out = reassemble(chapters, rewritten)
    assert out == "A1x\nA2x\n\nB1x\n\nC1x"


def test_blank_sections_preserved():
    text = "Hello\n\n\nWorld"
    chapters = parse_document(text)
    # "\n\n\n" → chapters: "Hello", "", "World" or similar depending on split
    section_map = {
        (c.index, s.section_index): s.text for c in chapters for s in c.sections
    }
    assert reassemble(chapters, section_map) == text
