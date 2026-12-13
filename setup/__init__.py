"""Reproducible orchestration for the SLM long-horizon study.

This package owns manifests, Slurm entry points, trace packaging, and judge
inputs.  It deliberately treats ``AQA-Bench`` as a local task-environment
adapter rather than extending it as the study's public benchmark.
"""

PROTOCOL_VERSION = "traversal_vi_v1"
