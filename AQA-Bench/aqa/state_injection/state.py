"""TraversalState — ground-truth state maintained by the harness.

The harness (not the model) owns this object. It is updated after each
valid step and passed to the active StateInjector to format for prompt
injection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set


@dataclass
class TraversalState:
    """Ground-truth traversal state, maintained by the harness.

    Attributes:
        current_node: The node the model is currently at.
        visited: Set of all nodes visited so far (including start).
        path_history: Ordered list of observed moves. This is an audit trail,
            not the DFS stack.
        dfs_stack: Canonical DFS root-to-current stack. It changes on
            backtracking and is the state exposed by DFS injectors.
        bfs_queue: Pending discovered nodes in FIFO order, with neighbors
            appended in ascending order. Only reached-node adjacency is read.
        adjacency: Full graph topology — adjacency[node] = list of neighbors.
        algorithm: "bfs" or "dfs" — affects what state is rendered.
    """

    current_node: int
    visited: Set[int] = field(default_factory=set)
    path_history: List[int] = field(default_factory=list)
    dfs_stack: List[int] = field(default_factory=list)
    adjacency: Dict[int, List[int]] = field(default_factory=dict)
    algorithm: str = "bfs"
    bfs_queue: List[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Initialize algorithm state before the first action."""
        if self.algorithm == "dfs" and not self.dfs_stack:
            self.dfs_stack = [self.current_node]
        elif self.algorithm == "bfs" and not self.bfs_queue:
            self._enqueue_bfs_neighbors()

    def _enqueue_bfs_neighbors(self) -> None:
        """Discover only the reached node's neighbors; never scan unseen nodes."""
        known = self.visited | set(self.bfs_queue)
        self.bfs_queue.extend(
            node for node in sorted(set(self.adjacency.get(self.current_node, [])))
            if node not in known
        )

    @property
    def frontier(self) -> List[int]:
        """Unvisited neighbors of the current node, sorted for determinism."""
        neighbors = self.adjacency.get(self.current_node, [])
        return sorted(set(neighbors) - self.visited)

    def update(self, next_node: int, graph_adjacency: Dict[int, List[int]]) -> None:
        """Update state after a valid step.

        Args:
            next_node: The node the model just moved to.
            graph_adjacency: Full graph adjacency dict (may change if graph
                             is discovered incrementally, but in AQA-Bench
                             it's static).
        """
        self.current_node = next_node
        self.visited.add(next_node)
        self.path_history.append(next_node)
        self.adjacency = graph_adjacency

        if self.algorithm == "dfs":
            # In a valid DFS trace a visited destination is the parent.  Using
            # the nearest existing ancestor also leaves a truthful, inspectable
            # state if a model makes an algorithmically invalid move.
            if next_node in self.dfs_stack:
                self.dfs_stack = self.dfs_stack[:self.dfs_stack.index(next_node) + 1]
            else:
                self.dfs_stack.append(next_node)

        elif self.algorithm == "bfs":
            # Remove the actual accepted move even if it deviated from FIFO.
            # Keep remaining discovery order and never repeat visited nodes.
            self.bfs_queue = [node for node in self.bfs_queue if node not in self.visited]
            self._enqueue_bfs_neighbors()
