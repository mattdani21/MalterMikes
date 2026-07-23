"""Load agent-testing suites and registry from disk."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence


def default_suites_root() -> Path:
    """Resolve suites directory (repo root /suites)."""
    # src/section_humanizer/agent_testing/suites.py → parents[3] = repo root
    here = Path(__file__).resolve()
    repo_suites = here.parents[3] / "suites"
    if repo_suites.is_dir():
        return repo_suites
    # Fallback: cwd/suites for editable installs from other roots
    cwd_suites = Path.cwd() / "suites"
    if cwd_suites.is_dir():
        return cwd_suites
    return repo_suites


@dataclass
class SuiteDocument:
    id: str
    path: Path
    genre: str = "general"
    section: str = "full"
    weight: float = 1.0
    notes: str = ""
    text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "path": str(self.path),
            "genre": self.genre,
            "section": self.section,
            "weight": self.weight,
            "notes": self.notes,
            "chars": len(self.text),
            "words": len(self.text.split()),
        }


@dataclass
class TestSuite:
    id: str
    name: str
    description: str = ""
    priority: int = 100
    weight: float = 1.0
    target_ai_score: float = 0.28
    min_cosine: float = 0.85
    max_iterations: int = 5
    documents: List[SuiteDocument] = field(default_factory=list)
    root: Optional[Path] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "priority": self.priority,
            "weight": self.weight,
            "target_ai_score": self.target_ai_score,
            "min_cosine": self.min_cosine,
            "max_iterations": self.max_iterations,
            "document_count": len(self.documents),
            "documents": [d.to_dict() for d in self.documents],
        }


@dataclass
class SuiteRegistry:
    version: int
    primary_suite: str
    primary_genres: List[str]
    suite_ids: List[str]
    default_target_ai_score: float = 0.28
    default_min_cosine: float = 0.85
    default_max_iterations: int = 5
    root: Optional[Path] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "primary_suite": self.primary_suite,
            "primary_genres": self.primary_genres,
            "suite_ids": self.suite_ids,
            "default_target_ai_score": self.default_target_ai_score,
            "default_min_cosine": self.default_min_cosine,
            "default_max_iterations": self.default_max_iterations,
            "root": str(self.root) if self.root else None,
        }


def load_registry(root: Optional[Path] = None) -> SuiteRegistry:
    root = Path(root) if root else default_suites_root()
    path = root / "registry.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return SuiteRegistry(
        version=int(data.get("version", 1)),
        primary_suite=str(data.get("primary_suite", "academic")),
        primary_genres=list(data.get("primary_genres", ["dissertation", "thesis"])),
        suite_ids=list(data.get("suites", [])),
        default_target_ai_score=float(data.get("default_target_ai_score", 0.28)),
        default_min_cosine=float(data.get("default_min_cosine", 0.85)),
        default_max_iterations=int(data.get("default_max_iterations", 5)),
        root=root,
    )


def load_suite(suite_id: str, root: Optional[Path] = None) -> TestSuite:
    root = Path(root) if root else default_suites_root()
    suite_dir = root / suite_id
    manifest_path = suite_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Suite manifest not found: {manifest_path}")

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    documents: List[SuiteDocument] = []
    for doc in data.get("documents", []):
        rel = doc["path"]
        doc_path = suite_dir / rel
        text = doc_path.read_text(encoding="utf-8")
        documents.append(
            SuiteDocument(
                id=doc["id"],
                path=doc_path,
                genre=doc.get("genre", "general"),
                section=doc.get("section", "full"),
                weight=float(doc.get("weight", 1.0)),
                notes=doc.get("notes", ""),
                text=text,
            )
        )

    return TestSuite(
        id=data["id"],
        name=data.get("name", data["id"]),
        description=data.get("description", ""),
        priority=int(data.get("priority", 100)),
        weight=float(data.get("weight", 1.0)),
        target_ai_score=float(data.get("target_ai_score", 0.28)),
        min_cosine=float(data.get("min_cosine", 0.85)),
        max_iterations=int(data.get("max_iterations", 5)),
        documents=documents,
        root=suite_dir,
    )


def load_suites(
    suite_ids: Optional[Sequence[str]] = None,
    root: Optional[Path] = None,
    *,
    genres: Optional[Sequence[str]] = None,
) -> List[TestSuite]:
    root = Path(root) if root else default_suites_root()
    registry = load_registry(root)
    ids = list(suite_ids) if suite_ids else list(registry.suite_ids)
    suites = [load_suite(sid, root=root) for sid in ids]
    suites.sort(key=lambda s: s.priority)

    if genres:
        genre_set = {g.lower() for g in genres}
        filtered: List[TestSuite] = []
        for suite in suites:
            docs = [d for d in suite.documents if d.genre.lower() in genre_set]
            if not docs:
                continue
            filtered.append(
                TestSuite(
                    id=suite.id,
                    name=suite.name,
                    description=suite.description,
                    priority=suite.priority,
                    weight=suite.weight,
                    target_ai_score=suite.target_ai_score,
                    min_cosine=suite.min_cosine,
                    max_iterations=suite.max_iterations,
                    documents=docs,
                    root=suite.root,
                )
            )
        return filtered
    return suites


def list_suite_summaries(root: Optional[Path] = None) -> List[dict[str, Any]]:
    suites = load_suites(root=root)
    return [
        {
            "id": s.id,
            "name": s.name,
            "priority": s.priority,
            "weight": s.weight,
            "documents": len(s.documents),
            "target_ai_score": s.target_ai_score,
            "genres": sorted({d.genre for d in s.documents}),
        }
        for s in suites
    ]
