"""Per-section reporting dataclasses."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, List, Optional


@dataclass
class SectionReport:
    chapter_index: int
    section_index: int
    original: str
    rewritten: str
    initial_ai_score: float
    final_ai_score: float
    cosine: Optional[float] = None
    attempts: int = 0
    skipped: bool = False
    meaning_failures: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HumanizeReport:
    initial_ai_score: Optional[float] = None
    final_ai_score: Optional[float] = None
    sections: List[SectionReport] = field(default_factory=list)
    preset: Optional[str] = None
    intensity: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_ai_score": self.initial_ai_score,
            "final_ai_score": self.final_ai_score,
            "preset": self.preset,
            "intensity": self.intensity,
            "section_count": len(self.sections),
            "sections": [s.to_dict() for s in self.sections],
        }
