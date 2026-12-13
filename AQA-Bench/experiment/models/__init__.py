"""Model config registry.

Auto-discovers all BaseModelConfig subclasses in this package.
Access models by name via MODELS dict or get_model_config().
"""

from .base import BaseModelConfig
from .qwen35_4b import Qwen35_4B
from .qwen35_2b import Qwen35_2B
from .qwen35_08b import Qwen35_08B
from .qwen3_17b import Qwen3_17B
from .gemma4_e4b import Gemma4E4B

# Registry: short name → config class
MODELS = {
    "qwen35_4b": Qwen35_4B,
    "qwen35_2b": Qwen35_2B,
    "qwen35_08b": Qwen35_08B,
    "qwen3_17b": Qwen3_17B,
    "gemma4_e4b": Gemma4E4B,
}


def get_model_config(name: str) -> BaseModelConfig:
    """Look up and instantiate a model config by short name."""
    if name not in MODELS:
        available = ", ".join(MODELS.keys())
        raise ValueError(f"Unknown model {name!r}. Available: {available}")
    return MODELS[name]()


__all__ = ["BaseModelConfig", "Qwen35_4B", "Qwen35_2B", "Qwen35_08B", "Qwen3_17B", "Gemma4E4B", "MODELS", "get_model_config"]
