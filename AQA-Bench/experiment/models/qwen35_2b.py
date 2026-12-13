"""Qwen3.5-2B model configuration for the intermediate-size comparison."""

from dataclasses import dataclass
from typing import Optional

from .base import BaseModelConfig


@dataclass
class Qwen35_2B(BaseModelConfig):
    """Qwen3.5-2B — intermediate Qwen comparison model.

    The deployment profile intentionally mirrors the 4B Qwen settings so the
    parameter-scale comparison changes model size, not an unrelated sampler.
    Phase B remains responsible for pinning the final calibrated profile.
    """

    name: str = "qwen35_2b"
    model_id: str = "Qwen/Qwen3.5-2B"
    reasoning_parser: str = "qwen3"

    temperature: float = 0.0
    top_p: float = 0.95
    top_k: int = 20
    presence_penalty: float = 1.5

    no_thinking_tokens: int = 128
    thinking_tokens: int = 8192
    thinking_token_budget: Optional[int] = 2048
