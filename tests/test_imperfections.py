"""Tests for rule-based imperfections."""

from section_humanizer.imperfections import (
    add_imperfections,
    apply_punctuation_quirks,
    apply_typo,
)
import random


def test_typo_is_seedable():
    text = "the and that with for you are have this they"
    a = apply_typo(text, intensity=10.0, rng=random.Random(1))
    b = apply_typo(text, intensity=10.0, rng=random.Random(1))
    assert a == b
    # High intensity should change at least something
    assert a != text


def test_missing_comma_actually_removes_comma():
    text = "However, readers prefer natural prose."
    out = apply_punctuation_quirks(text, intensity=100.0, rng=random.Random(0))
    # With intensity forced high and seeded, comma after However should be removable
    # Run many seeds until we hit the missing_comma branch at least once.
    found = False
    for seed in range(200):
        candidate = apply_punctuation_quirks(text, intensity=50.0, rng=random.Random(seed))
        if "However " in candidate and "However," not in candidate:
            found = True
            break
    assert found


def test_add_imperfections_empty_and_zero():
    assert add_imperfections("", 0.5) == ""
    assert add_imperfections("Hello world.", 0.0) == "Hello world."


def test_add_imperfections_deterministic_with_seed():
    text = "However, they're going to the store and that is fine."
    a = add_imperfections(text, intensity=0.9, seed=123)
    b = add_imperfections(text, intensity=0.9, seed=123)
    assert a == b
