from aqa.core import Config

# Base vLLM config — model-specific params (top_k, presence_penalty, etc.)
# are defined in experiment/models/<model>.py, not here.
VLLM_CONFIG = Config(
    NAME="VLLMModel",
    MAX_NEW_TOKENS=128,
    TEMPERATURE=0.0,
    TOP_P=1.0,
    GPU_MEMORY_UTILIZATION=0.85,
    MAX_MODEL_LEN=None,
    TENSOR_PARALLEL_SIZE=1,
)

__all__ = ["VLLM_CONFIG"]
