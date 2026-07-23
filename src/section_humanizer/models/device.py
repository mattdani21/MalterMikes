"""Shared device / seeding helpers for local model loading."""

from __future__ import annotations

import logging
import random
from typing import Optional

import numpy as np

logger = logging.getLogger("section_humanizer")


def resolve_torch_device(device: int) -> str:
    """Map CLI device index to a torch device string."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("torch is required") from exc

    if device >= 0 and torch.cuda.is_available():
        return f"cuda:{device}"
    if device >= 0 and not torch.cuda.is_available():
        logger.warning("CUDA device %s requested but unavailable; falling back to CPU", device)
    return "cpu"


def pipeline_device(device: int) -> int:
    """Device argument for transformers.pipeline (-1 CPU, >=0 GPU)."""
    try:
        import torch
    except ImportError:  # pragma: no cover
        return -1
    if device >= 0 and torch.cuda.is_available():
        return device
    return -1


def set_seed(seed: Optional[int]) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass
