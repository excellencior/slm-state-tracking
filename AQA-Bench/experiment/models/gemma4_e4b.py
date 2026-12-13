"""Gemma 4 E4B model configuration."""

from dataclasses import dataclass

from .base import BaseModelConfig


@dataclass
class Gemma4E4B(BaseModelConfig):
    """Gemma 4 E4B — 4B parameter hybrid-thinking model.

    Thinking uses <|channel>...<channel|> tokens, parsed by gemma4 reasoning parser.
    Default thinking behavior is OFF (must explicitly enable).
    """

    name: str = "gemma4_e4b"
    model_id: str = "google/gemma-4-e4b-it"
    reasoning_parser: str = "gemma4"

    # Generation params (Gemma4 defaults)
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = None
    presence_penalty: float = 0.0

    # Token budgets
    no_thinking_tokens: int = 128
    thinking_tokens: int = 16384
