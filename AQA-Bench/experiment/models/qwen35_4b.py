"""Qwen3.5-4B model configuration."""

from dataclasses import dataclass

from .base import BaseModelConfig


@dataclass
class Qwen35_4B(BaseModelConfig):
    """Qwen3.5-4B — 4B parameter hybrid-thinking model.

    Recommended generation params from model card:
    - top_k=20, top_p=0.95, presence_penalty=1.5
    - temperature=0.0 for deterministic (greedy) decoding
    - Thinking enabled by default; must explicitly disable with enable_thinking=False
    """

    name: str = "qwen35_4b"
    model_id: str = "Qwen/Qwen3.5-4B"
    reasoning_parser: str = "qwen3"

    # Model-specific generation params (from Qwen3.5 model card)
    temperature: float = 0.0
    top_p: float = 0.95
    top_k: int = 20
    presence_penalty: float = 1.5

    # Token budgets
    no_thinking_tokens: int = 128
    thinking_tokens: int = 16384
