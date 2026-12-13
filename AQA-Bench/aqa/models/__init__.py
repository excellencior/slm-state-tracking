# Core models (oracle solvers for benchmark testing)
from .bfs_model import BFSModel
from .bs_model import BSModel
from .build import build_model
from .dfs_model import DFSModel

# vLLM server-client model (primary inference backend)
try:
    from .vllm_model import VLLMModel
except ImportError:
    pass
