"""Qwen3-1.7B model configuration."""

from dataclasses import dataclass
from typing import Optional

from .base import BaseModelConfig


@dataclass
class Qwen3_17B(BaseModelConfig):
    """Qwen3-1.7B — 1.7B parameter hybrid-thinking model.

    Model card recommended sampling parameters:
        Thinking mode:     temperature=0.6, top_p=0.95, top_k=20
        Non-thinking mode: temperature=0.7, top_p=0.8,  top_k=20

    Note: Qwen3 model card explicitly warns against greedy decoding
    (temperature=0.0), stating it can cause "performance degradation
    and repetitive outputs". We start with 0.0 for deterministic eval;
    increase to 0.6 if results show degenerate outputs.
    """

    name: str = "qwen3_17b"
    model_id: str = "Qwen/Qwen3-1.7B"
    reasoning_parser: str = "qwen3"

    # Generation params — greedy for deterministic eval
    temperature: float = 0.0
    top_p: float = 0.95
    top_k: int = 20
    presence_penalty: float = 0.0  # Qwen3 card says 0-2 if repetitions occur

    # Token budgets
    no_thinking_tokens: int = 128
    thinking_tokens: int = 4096
    thinking_token_budget: Optional[int] = 2048
