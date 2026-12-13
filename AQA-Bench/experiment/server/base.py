"""
Base server configuration.

Defines how to start the vLLM serve process for a given model.
Subclass and override attributes to configure a new model's server.
"""

from __future__ import annotations

import os
import json
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class BaseServerConfig:
    """Base configuration for vLLM server instances."""

    # ── Model ────────────────────────────────────────────────────
    model_path: str = ""                    # HuggingFace ID (fallback)
    local_model_path: Optional[str] = None  # Local path to model weights
    reasoning_parser: str = ""              # --reasoning-parser value

    # ── Resource allocation ──────────────────────────────────────
    max_model_len: int = 32768
    gpu_memory_utilization: float = 0.90
    tensor_parallel_size: int = 1

    # ── Extra flags ──────────────────────────────────────────────
    extra_flags: List[str] = field(default_factory=list)

    # ── Runtime ──────────────────────────────────────────────────
    host: str = "0.0.0.0"
    port: int = 8000

    def resolve_model_path(self) -> str:
        """Resolve explicit or study-prefetched local weights before the HF ID."""
        if self.local_model_path and os.path.isdir(self.local_model_path):
            return self.local_model_path
        model_root = os.environ.get("LHM_MODEL_ROOT")
        if model_root:
            provenance_path = os.path.join(model_root, "MODEL_PROVENANCE.json")
            try:
                with open(provenance_path, encoding="utf-8") as source:
                    records = json.load(source).get("models", {}).values()
                for record in records:
                    if record.get("repo_id") == self.model_path and os.path.isdir(record.get("local_dir", "")):
                        return record["local_dir"]
            except (OSError, ValueError, AttributeError):
                pass
            prefetched = os.path.join(model_root, self.model_path)
            if os.path.isdir(prefetched):
                return prefetched
        return self.model_path

    def serve_command(self) -> str:
        """Generate the full `vllm serve` command string."""
        resolved = self.resolve_model_path()
        parts = [
            "vllm serve", f'"{resolved}"',
            f"--reasoning-parser {self.reasoning_parser}",
            f"--gpu-memory-utilization {self.gpu_memory_utilization}",
            f"--max-model-len {self.max_model_len}",
        ]
        if self.tensor_parallel_size > 1:
            parts.append(f"--tensor-parallel-size {self.tensor_parallel_size}")
        if self.host != "0.0.0.0":
            parts.append(f"--host {self.host}")
        if self.port != 8000:
            parts.append(f"--port {self.port}")
        parts.extend(self.extra_flags)
        return " \\\n    ".join(parts)

    def print_command(self):
        """Print the serve command to stdout."""
        print(self.serve_command())

    @property
    def api_base(self) -> str:
        """Return the API base URL for this server."""
        return f"http://localhost:{self.port}/v1"

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"model_path={self.model_path!r}, "
            f"port={self.port})"
        )
