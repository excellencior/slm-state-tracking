"""
Base model configuration.

To add a new model, subclass BaseModelConfig and set model-specific attributes.
The framework will use these to build the VLLMModel and generation parameters.

Example:
    class MyNewModel(BaseModelConfig):
        name = "my_model"
        model_id = "org/my-model"
        local_model_path = "/models/my-model"  # optional local path
        reasoning_parser = "deepseek_r1"
        top_k = 50
        thinking_tokens = 8192
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class BaseModelConfig:
    """Abstract base for model configurations.

    Subclasses define model-specific generation parameters.
    The Experiment class uses these to build VLLMModel instances.
    """

    # ── Identity ─────────────────────────────────────────────────
    name: str = ""                          # Short name for paths/logs
    model_id: str = ""                      # HuggingFace ID (fallback)
    local_model_path: Optional[str] = None  # Local path to model weights
    reasoning_parser: str = ""              # vLLM reasoning parser name

    # ── Generation defaults (override per model) ─────────────────
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: Optional[int] = None
    presence_penalty: float = 0.0
    seed: Optional[int] = None

    # ── Token budget per thinking mode ───────────────────────────
    no_thinking_tokens: int = 128
    thinking_tokens: int = 16384
    thinking_token_budget: Optional[int] = 2048  # server-enforced cap on thinking tokens

    # ── API ──────────────────────────────────────────────────────
    api_base: str = "http://localhost:8000/v1"
    model_memory: Optional[dict] = None

    def get_max_new_tokens(self, thinking: bool) -> int:
        """Return token budget for the given thinking mode."""
        return self.thinking_tokens if thinking else self.no_thinking_tokens

    def resolve_model_id(self) -> str:
        """Resolve the model identifier: prefer local path if it exists, else HF ID."""
        if self.local_model_path and os.path.isdir(self.local_model_path):
            return self.local_model_path
        return self.model_id

    def get_generation_params(self, thinking: bool) -> dict:
        """Build the generation parameter dict for VLLMModel."""
        params = {
            "model_id": self.resolve_model_id(),
            "max_new_tokens": self.get_max_new_tokens(thinking),
            "temperature": self.temperature,
            "top_p": self.top_p,
            "enable_thinking": thinking,
            "api_base": self.api_base,
        }
        if thinking and self.thinking_token_budget is not None:
            params["thinking_token_budget"] = self.thinking_token_budget
        if self.top_k is not None:
            params["top_k"] = self.top_k
        if self.presence_penalty != 0.0:
            params["presence_penalty"] = self.presence_penalty
        if self.seed is not None:
            params["seed"] = self.seed
        if self.model_memory:
            params["model_memory"] = self.model_memory
        return params

    def build_vllm_model(self, thinking: bool):
        """Instantiate a VLLMModel with this config's parameters."""
        from aqa.models.vllm_model import VLLMModel

        params = self.get_generation_params(thinking)
        return VLLMModel(**params)

    def get_output_name(self, thinking: bool) -> str:
        """Return a short model name for output directories."""
        suffix = "-thinking" if thinking else ""
        return f"{self.name}{suffix}"

    def get_run_config(self) -> dict:
        """Return the full run configuration for recording in summaries.

        Includes model sampling parameters from the dataclass plus
        server-level settings read from the matching server config.
        """
        import sys

        # Server-level settings from the matching server config
        max_model_len = None
        extra_vllm_flags = ""
        try:
            from experiment.server import get_server_config
            server_cfg = get_server_config(self.name)
            max_model_len = server_cfg.max_model_len
            extra_vllm_flags = " ".join(server_cfg.extra_flags) if server_cfg.extra_flags else ""
        except (ValueError, ImportError):
            pass

        config: dict = {
            # Sampling / generation parameters
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "presence_penalty": self.presence_penalty,
            "seed": self.seed,
            # Token budgets
            "max_output_tokens_thinking": self.thinking_tokens,
            "max_output_tokens_no_thinking": self.no_thinking_tokens,
            "thinking_token_budget": self.thinking_token_budget,
            # Server-level settings
            "max_model_len": max_model_len,
            "extra_vllm_flags": extra_vllm_flags,
            "extra_aqa_flags": " ".join(sys.argv[1:]),
        }
        if self.model_memory:
            config["model_memory"] = self.model_memory
        return config

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"name={self.name!r}, model_id={self.model_id!r}, "
            f"reasoning_parser={self.reasoning_parser!r})"
        )
