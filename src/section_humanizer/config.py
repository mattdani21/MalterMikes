"""Configuration dataclasses and strength presets for Section Humanizer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from typing import Any, Mapping, Optional


class Preset(str, Enum):
    LIGHT = "light"
    STANDARD = "standard"
    ENHANCED = "enhanced"
    STEALTH = "stealth"


# Stronger default for academic/agent chase (Hello-SimpleAI often under-flags technical prose)
HARD_DETECTOR_MODEL = "fakespot-ai/roberta-base-ai-text-detection-v1"


@dataclass
class ModelConfig:
    paraphraser_model: str = "humarin/chatgpt_paraphraser_on_T5_base"
    detector_model: str = HARD_DETECTOR_MODEL
    similarity_model: str = "all-MiniLM-L6-v2"
    entailment_model: str = "roberta-large-mnli"
    use_gpt2: bool = False
    gpt2_model: str = "gpt2"


@dataclass
class HumanizerConfig:
    """Full runtime configuration for the hierarchical humanizer."""

    models: ModelConfig = field(default_factory=ModelConfig)
    intensity: float = 0.5
    max_attempts: int = 5
    base_candidates: int = 5
    candidate_growth: int = 2
    similarity_threshold: float = 0.90
    similarity_margin: float = 0.08
    nli_neutral_min_score: float = 0.70
    use_nli: bool = True
    early_exit_ai_score: float = 0.25
    skip_if_ai_below: float = 0.30
    final_imperfection_ai_threshold: float = 0.40
    context_sentences_global: int = 2
    prev_paragraph_prompt: int = 2
    prev_paragraph_memory: int = 4
    device: int = -1  # -1 = CPU, >=0 = CUDA index
    seed: Optional[int] = 42
    max_input_length: int = 256
    max_output_length: int = 256
    detector_max_length: int = 512
    progress: bool = True
    use_structural: bool = True
    rewrite_from_best: bool = True
    target_ai_score: Optional[float] = None
    sentence_chunk_size: int = 2  # split long paragraphs into N-sentence chunks

    def with_overrides(self, **kwargs: Any) -> "HumanizerConfig":
        return replace(self, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


_PRESET_OVERRIDES: Mapping[Preset, Mapping[str, Any]] = {
    Preset.LIGHT: {
        "intensity": 0.3,
        "max_attempts": 3,
        "base_candidates": 3,
        "candidate_growth": 1,
        "early_exit_ai_score": 0.35,
        "skip_if_ai_below": 0.35,
    },
    Preset.STANDARD: {
        "intensity": 0.5,
        "max_attempts": 5,
        "base_candidates": 5,
        "candidate_growth": 2,
        "early_exit_ai_score": 0.25,
        "skip_if_ai_below": 0.30,
    },
    Preset.ENHANCED: {
        "intensity": 0.8,
        "max_attempts": 7,
        "base_candidates": 7,
        "candidate_growth": 3,
        "early_exit_ai_score": 0.20,
        "skip_if_ai_below": 0.25,
    },
    Preset.STEALTH: {
        "intensity": 0.95,
        "max_attempts": 12,
        "base_candidates": 10,
        "candidate_growth": 2,
        "early_exit_ai_score": 0.10,
        "skip_if_ai_below": 0.10,
        "final_imperfection_ai_threshold": 0.12,
        "target_ai_score": 0.10,
        "similarity_threshold": 0.82,
        "similarity_margin": 0.10,
        "use_structural": True,
        "rewrite_from_best": True,
        "sentence_chunk_size": 2,
        "max_input_length": 384,
        "max_output_length": 384,
    },
}

# Lighter MNLI for CPU / demo runs
FAST_ENTAILMENT_MODEL = "typeform/distilbert-base-uncased-mnli"


def apply_preset(config: HumanizerConfig, preset: Preset | str) -> HumanizerConfig:
    if isinstance(preset, str):
        preset = Preset(preset.lower())
    overrides = dict(_PRESET_OVERRIDES[preset])
    return config.with_overrides(**overrides)


def apply_fast_profile(config: HumanizerConfig) -> HumanizerConfig:
    """Swap heavy MNLI for a DistilBERT variant suitable for CPU demos."""
    models = replace(config.models, entailment_model=FAST_ENTAILMENT_MODEL)
    return replace(config, models=models)


def config_from_args(
    *,
    preset: str = "standard",
    intensity: Optional[float] = None,
    max_attempts: Optional[int] = None,
    similarity_threshold: Optional[float] = None,
    use_nli: bool = True,
    use_gpt2: bool = False,
    device: int = -1,
    paraphraser_model: Optional[str] = None,
    detector_model: Optional[str] = None,
    entailment_model: Optional[str] = None,
    context_sentences_global: Optional[int] = None,
    seed: Optional[int] = 42,
    fast: bool = False,
    progress: bool = True,
) -> HumanizerConfig:
    cfg = apply_preset(HumanizerConfig(), preset)
    models = cfg.models
    if paraphraser_model:
        models = replace(models, paraphraser_model=paraphraser_model)
    if detector_model:
        models = replace(models, detector_model=detector_model)
    if entailment_model:
        models = replace(models, entailment_model=entailment_model)
    models = replace(models, use_gpt2=use_gpt2)

    overrides: dict[str, Any] = {
        "models": models,
        "use_nli": use_nli,
        "device": device,
        "seed": seed,
        "progress": progress,
    }
    if intensity is not None:
        overrides["intensity"] = intensity
    if max_attempts is not None:
        overrides["max_attempts"] = max_attempts
    if similarity_threshold is not None:
        overrides["similarity_threshold"] = similarity_threshold
    if context_sentences_global is not None:
        overrides["context_sentences_global"] = context_sentences_global

    cfg = cfg.with_overrides(**overrides)
    if fast:
        cfg = apply_fast_profile(cfg)
    return cfg
