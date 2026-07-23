"""Section-Aware Humanizer: local hierarchical AI-text humanization."""

from section_humanizer.config import HumanizerConfig, Preset, config_from_args
from section_humanizer.pipeline.humanizer import SectionHumanizer, HumanizeResult

__all__ = [
    "HumanizerConfig",
    "Preset",
    "SectionHumanizer",
    "HumanizeResult",
    "config_from_args",
]

__version__ = "1.0.0"
