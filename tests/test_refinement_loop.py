"""Refinement loop tests with fully mocked models."""

from section_humanizer.config import HumanizerConfig
from section_humanizer.pipeline.humanizer import SectionHumanizer
from section_humanizer.pipeline.meaning_gate import MeaningGate
from section_humanizer.pipeline.refinement import SectionRefiner
from section_humanizer.reporting import HumanizeReport


class FakeParaphraser:
    def __init__(self, candidates=None):
        self.candidates = candidates or []
        self.calls = []

    def paraphrase(self, text, *, context="", num_return_sequences=5, **kwargs):
        self.calls.append({"text": text, "context": context, "n": num_return_sequences})
        # Return diverse candidates including a "human" rewrite
        if self.candidates:
            return list(self.candidates)[:num_return_sequences]
        return [f"human rewrite of {text}", text]


class FakeDetector:
    def __init__(self, scores=None):
        # Map substring → score; default AI-ish
        self.scores = scores or {}
        self.default = 0.8

    def score(self, text: str) -> float:
        for key, val in self.scores.items():
            if key in text:
                return val
        if text.startswith("human rewrite"):
            return 0.15
        return self.default


class FakeSimilarity:
    def cosine(self, a: str, b: str) -> float:
        if a == b:
            return 1.0
        if "human rewrite" in b:
            return 0.95
        if "drift" in b:
            return 0.2
        return 0.95


def _make_refiner(**overrides):
    cfg = HumanizerConfig(
        max_attempts=3,
        base_candidates=2,
        candidate_growth=1,
        skip_if_ai_below=0.3,
        early_exit_ai_score=0.25,
        intensity=0.5,
        seed=0,
        use_nli=False,
    )
    paraphraser = FakeParaphraser()
    detector = FakeDetector()
    gate = MeaningGate(FakeSimilarity(), use_nli=False, threshold=0.9)
    refiner = SectionRefiner(paraphraser, detector, gate, cfg)
    return refiner, paraphraser, detector


def test_refinement_picks_lowest_ai_score():
    refiner, paraphraser, _ = _make_refiner()
    paraphraser.candidates = [
        "drift far away nonsense",
        "human rewrite of section",
        "still robotic prose",
    ]
    result = refiner.refine(
        "still robotic prose",
        global_ctx="Global",
        chapter_ctx="Chapter",
        prev_paragraphs=[],
    )
    assert "human rewrite" in result.text
    assert result.final_ai_score < result.initial_ai_score
    assert result.skipped is False
    assert paraphraser.calls[0]["context"]  # context injected


def test_refinement_skips_low_ai_score():
    cfg = HumanizerConfig(skip_if_ai_below=0.5, seed=1, use_nli=False)
    detector = FakeDetector(scores={"already human": 0.1})
    paraphraser = FakeParaphraser()
    gate = MeaningGate(FakeSimilarity(), use_nli=False)
    refiner = SectionRefiner(paraphraser, detector, gate, cfg)
    result = refiner.refine(
        "already human",
        global_ctx="",
        chapter_ctx="",
        prev_paragraphs=[],
    )
    assert result.skipped is True
    assert paraphraser.calls == []


def test_full_document_pipeline_with_mocks():
    cfg = HumanizerConfig(
        max_attempts=2,
        base_candidates=2,
        skip_if_ai_below=0.3,
        early_exit_ai_score=0.2,
        use_nli=False,
        seed=7,
        progress=False,
    )
    paraphraser = FakeParaphraser()
    detector = FakeDetector()
    similarity = FakeSimilarity()
    gate = MeaningGate(similarity, use_nli=False, threshold=0.9)
    refiner = SectionRefiner(paraphraser, detector, gate, cfg)

    humanizer = SectionHumanizer(
        cfg,
        paraphraser=paraphraser,
        detector=detector,
        similarity=similarity,
        nli=None,
        meaning_gate=gate,
        refiner=refiner,
    )

    text = "First paragraph about AI writing tools.\n\nSecond chapter starts here."
    result = humanizer.humanize_full_text(text, preset="standard")
    assert isinstance(result.report, HumanizeReport)
    assert result.report.initial_ai_score is not None
    assert result.report.final_ai_score is not None
    assert len(result.report.sections) >= 2
    assert "human rewrite" in result.text
    # score() path
    assert humanizer.score(result.text) <= 1.0
