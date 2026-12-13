from .benchmarks import BENCHMARK_BASE_CONFIG
from .config import Config

BASE_CONFIG = Config(
    BENCHMARK=BENCHMARK_BASE_CONFIG,
    EVAL=Config(
        TIMES=400,
        NUM_EXAMPLES=0,
        TEACHER_FORCING=False,
        WEAK_TG_CHANCES=0,
        RESUME=True,
        STOP_AFTER_INSTANCES=None,
    ),
)
