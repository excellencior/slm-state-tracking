"""vLLM server configuration for Qwen3.5-2B."""

from dataclasses import dataclass, field
from typing import List

from .base import BaseServerConfig


@dataclass
class Qwen35_2BServer(BaseServerConfig):
    """Single-GPU Qwen3.5-2B server configuration."""

    model_path: str = "Qwen/Qwen3.5-2B"
    reasoning_parser: str = "qwen3"
    max_model_len: int = 32768
    gpu_memory_utilization: float = 0.90
    extra_flags: List[str] = field(default_factory=lambda: [
        "--language-model-only",
        "--gdn-prefill-backend", "triton",
        "--enable-prefix-caching",
    ])
