"""vLLM server configuration for Qwen3-1.7B."""

from dataclasses import dataclass, field
from typing import List

from .base import BaseServerConfig


@dataclass
class Qwen3_17BServer(BaseServerConfig):
    """Server config for Qwen3-1.7B on a single GPU."""

    model_path: str = "Qwen/Qwen3-1.7B"
    reasoning_parser: str = "qwen3"
    max_model_len: int = 32768
    gpu_memory_utilization: float = 0.50
    extra_flags: List[str] = field(default_factory=lambda: [
        "--enable-prefix-caching",
    ])
