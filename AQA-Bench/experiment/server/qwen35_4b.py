"""vLLM server configuration for Qwen3.5-4B."""

from dataclasses import dataclass, field
from typing import List

from .base import BaseServerConfig


@dataclass
class Qwen35_4BServer(BaseServerConfig):
    """Server config for Qwen3.5-4B on a single GPU (e.g., RTX 4090 24GB)."""

    model_path: str = "Qwen/Qwen3.5-4B"
    reasoning_parser: str = "qwen3"
    max_model_len: int = 32768
    gpu_memory_utilization: float = 0.90
    extra_flags: List[str] = field(default_factory=lambda: [
        "--language-model-only",
        "--gdn-prefill-backend", "triton",
        "--enable-prefix-caching",
    ])
