"""Tests for cosine + NLI meaning gate semantics."""

from section_humanizer.pipeline.meaning_gate import MeaningGate


class FakeSimilarity:
    def __init__(self, value: float):
        self.value = value

    def cosine(self, a: str, b: str) -> float:
        return self.value


class FakeNLI:
    def __init__(self, label: str, score: float, neutral_min_score: float = 0.7):
        self.label = label
        self.score = score
        self.neutral_min_score = neutral_min_score

    def check(self, premise: str, hypothesis: str):
        return self.label, self.score


def test_accept_on_high_cosine_without_nli():
    gate = MeaningGate(FakeSimilarity(0.95), nli=None, threshold=0.9, use_nli=False)
    result = gate.evaluate("a", "b")
    assert result.accepted
    assert result.nli_used is False


def test_reject_low_cosine_without_borderline_nli():
    gate = MeaningGate(
        FakeSimilarity(0.5),
        nli=FakeNLI("entailment", 0.99),
        threshold=0.9,
        margin=0.08,
        use_nli=True,
    )
    result = gate.evaluate("a", "b")
    # 0.5 is far below 0.9 - 0.08, so NLI must NOT rescue it
    assert result.accepted is False
    assert result.nli_used is False


def test_borderline_cosine_uses_nli_entailment():
    gate = MeaningGate(
        FakeSimilarity(0.85),
        nli=FakeNLI("entailment", 0.9),
        threshold=0.9,
        margin=0.08,
        use_nli=True,
    )
    result = gate.evaluate("a", "b")
    assert result.accepted is True
    assert result.nli_used is True
    assert result.nli_label == "entailment"


def test_borderline_cosine_rejects_contradiction():
    gate = MeaningGate(
        FakeSimilarity(0.85),
        nli=FakeNLI("contradiction", 0.9),
        threshold=0.9,
        margin=0.08,
        use_nli=True,
    )
    assert gate.preserved("a", "b") is False


def test_identical_strings_short_circuit():
    gate = MeaningGate(FakeSimilarity(0.0), threshold=0.9)
    assert gate.evaluate("same", "same").cosine == 1.0
