"""vLLM server configuration for Qwen3.5-0.8B."""

from dataclasses import dataclass, field
from typing import List

from .base import BaseServerConfig


@dataclass
class Qwen35_08BServer(BaseServerConfig):
    """Server config for Qwen3.5-0.8B on a single GPU."""

    model_path: str = "Qwen/Qwen3.5-0.8B"
    reasoning_parser: str = "qwen3"
    max_model_len: int = 32768
    gpu_memory_utilization: float = 0.90
    extra_flags: List[str] = field(default_factory=lambda: [
        "--language-model-only",
        "--enable-prefix-caching",
    ])
