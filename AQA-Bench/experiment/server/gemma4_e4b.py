"""vLLM server configuration for Gemma 4 E4B."""

from dataclasses import dataclass, field
from typing import List

from .base import BaseServerConfig


@dataclass
class Gemma4E4BServer(BaseServerConfig):
    """Server config for Gemma 4 E4B with local weights."""

    model_path: str = "google/gemma-4-e4b-it"
    reasoning_parser: str = "gemma4"
    max_model_len: int = 32768
    gpu_memory_utilization: float = 0.90
    extra_flags: List[str] = field(default_factory=list)
