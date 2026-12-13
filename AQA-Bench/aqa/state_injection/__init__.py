"""State injection module for AQA-Bench graph traversal experiments.

Provides:
    - TraversalState: ground-truth state dataclass
    - BaseInjector / RawInjector / RecencyRepeatInjector / RegistryInjector / SSVInjector
    - make_injector(): factory function

Usage:
    from aqa.state_injection import make_injector, TraversalState

    injector = make_injector("registry")
    state = TraversalState(current_node=0, visited={0}, path_history=[0],
                           adjacency=graph_adj, algorithm="bfs")
    prefix = injector.inject(state)
"""

from .state import TraversalState
from .injectors import (
    BaseInjector,
    RawInjector,
    RecencyRepeatInjector,
    RegistryInjector,
    SSVInjector,
    VIInjector,
    FullSAMInjector,
    make_injector,
    INJECTORS,
)

__all__ = [
    "TraversalState",
    "BaseInjector",
    "RawInjector",
    "RecencyRepeatInjector",
    "RegistryInjector",
    "SSVInjector",
    # Compatibility alias for the frozen ``vi`` condition identifier.
    "VIInjector",
    # Compatibility alias; new code should import SSVInjector.
    "FullSAMInjector",
    "make_injector",
    "INJECTORS",
]
