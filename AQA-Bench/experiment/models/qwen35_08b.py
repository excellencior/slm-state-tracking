"""Qwen3.5-0.8B model configuration."""

from dataclasses import dataclass
from typing import Optional

from .base import BaseModelConfig


@dataclass
class Qwen35_08B(BaseModelConfig):
    """Qwen3.5-0.8B — 0.8B parameter hybrid-thinking model.

    Model card recommended sampling parameters:
        Thinking mode:     temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5
        Non-thinking mode: temperature=0.7, top_p=0.8,  top_k=20, presence_penalty=1.5

    For AQA-Bench we use temperature=0.0 (greedy) for deterministic,
    reproducible evaluations. With greedy decoding, top_p/top_k have
    no effect but are kept at model card defaults for documentation.
    """

    name: str = "qwen35_08b"
    model_id: str = "Qwen/Qwen3.5-0.8B"
    reasoning_parser: str = "qwen3"

    # Generation params (model card defaults, greedy override for eval)
    temperature: float = 0.0
    top_p: float = 0.95
    top_k: int = 20
    presence_penalty: float = 1.5

    # Token budgets — smaller model, keep thinking budget conservative
    no_thinking_tokens: int = 128
    thinking_tokens: int = 4096
    thinking_token_budget: Optional[int] = 2048
