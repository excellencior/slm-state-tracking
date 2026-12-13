"""State injectors — Strategy pattern for the four experimental conditions.

Each injector takes a TraversalState and returns a string to prepend to
the prompt. The test loop calls injector.inject(state) before model(prompt).

Conditions:
    1. Raw            — No injection (returns empty string)
    2. Recency Repeat — Unstructured prose with the same information as Registry
    3. Registry       — Structured [STATE]...[/STATE] block
    4. SSV            — Self-Reported State Verification: Registry + a targeted
                         correction after a state-report discrepancy. The
                         frozen machine-readable condition ID remains ``vi``.
"""

from __future__ import annotations

import re
import warnings
from abc import ABC, abstractmethod
from typing import Optional

from .state import TraversalState


class BaseInjector(ABC):
    """Abstract base for state injectors."""

    def __init__(self, include_dfs_stack: bool = True, include_bfs_queue: bool = False):
        self.include_dfs_stack = include_dfs_stack
        self.include_bfs_queue = include_bfs_queue

    @abstractmethod
    def inject(self, state: TraversalState) -> str:
        """Return the string to prepend to the prompt, or empty string."""
        ...

    def record_model_output(self, state: TraversalState, reply: str) -> None:
        """Called after model reply. Only SSV uses this.

        Default: no-op. Override in SSV to parse [MY_STATE] tags.
        """
        pass

    @property
    def name(self) -> str:
        """Short condition name for logging/output dirs."""
        return self.__class__.__name__


class RawInjector(BaseInjector):
    """Condition 1: No injection. Baseline."""

    def inject(self, state: TraversalState) -> str:
        return ""

    @property
    def name(self) -> str:
        return "raw"


class RecencyRepeatInjector(BaseInjector):
    """Condition 2: Pure bookkeeping — visited set, current node, path.

    The protocol selects whether algorithm control state (DFS stack or
    BFS queue) is supplied in addition to current node and visited set.
    """

    def inject(self, state: TraversalState) -> str:
        visited_str = ", ".join(str(n) for n in sorted(state.visited))

        lines = [
            f"Reminder: so far you have visited {visited_str}. "
            f"You are currently at {state.current_node}.",
        ]

        # DFS: expose the canonical current stack, not the historical walk.
        if self.include_dfs_stack and state.algorithm == "dfs" and state.dfs_stack:
            stack_str = " → ".join(str(n) for n in state.dfs_stack)
            lines.append(f"Your current DFS stack is: {stack_str}.")

        if self.include_bfs_queue and state.algorithm == "bfs":
            queue_str = ", ".join(str(n) for n in state.bfs_queue)
            lines.append(f"Your current BFS queue (front first) is: [{queue_str}].")

        return "\n".join(lines)

    @property
    def name(self) -> str:
        return "recency_repeat"


class RegistryInjector(BaseInjector):
    """Condition 3: Structured [STATE]...[/STATE] key-value block.

    Pure bookkeeping — same information as RecencyRepeat (visited set,
    current node, path) but in a structured, machine-readable format.
    The protocol explicitly selects whether the DFS stack/BFS queue is exposed.
    """

    def inject(self, state: TraversalState) -> str:
        visited_str = ", ".join(str(n) for n in sorted(state.visited))

        lines = [
            "[STATE]",
            f"current_node: {state.current_node}",
            f"visited: [{visited_str}]",
        ]

        # DFS: include the canonical stack, not the traversal audit trail.
        if self.include_dfs_stack and state.algorithm == "dfs" and state.dfs_stack:
            stack_str = ", ".join(str(n) for n in state.dfs_stack)
            lines.append(f"dfs_stack: [{stack_str}]")

        if self.include_bfs_queue and state.algorithm == "bfs":
            queue_str = ", ".join(str(n) for n in state.bfs_queue)
            lines.append(f"bfs_queue: [{queue_str}]")

        lines.append("[/STATE]")
        return "\n".join(lines)

    @property
    def name(self) -> str:
        return "registry"


class SSVInjector(BaseInjector):
    """Condition 4: Self-Reported State Verification (SSV).

    The model must state its believed state via [MY_STATE] tags in its reply.
    The harness compares the model's claimed state to ground truth and injects
    a [CORRECTION] block if they diverge.

    Missing or malformed state reports are verification failures. The next
    turn receives one targeted correction containing the verified state.
    """

    def __init__(self, include_dfs_stack: bool = True, include_bfs_queue: bool = False):
        super().__init__(include_dfs_stack, include_bfs_queue)
        self._registry = RegistryInjector(include_dfs_stack, include_bfs_queue)
        self._model_claimed_current: Optional[int] = None
        self._model_claimed_visited: Optional[set] = None
        self._ground_truth_current: Optional[int] = None
        self._ground_truth_visited: Optional[set] = None
        self._correction_count: int = 0
        self._verification_failure_count: int = 0
        self._last_report_status: str = "not_recorded"
        self._report_statuses: list[str] = []

    def inject(self, state: TraversalState) -> str:
        # Start with Registry block
        base = self._registry.inject(state)

        # Add correction if model's previous claim was wrong
        corrections = []

        if self._last_report_status == "missing":
            corrections.append(
                "Your previous reply omitted the required [MY_STATE] report. "
                "Use the verified state below and include a complete state report this turn."
            )
        elif self._last_report_status == "malformed":
            corrections.append(
                "Your previous [MY_STATE] report was malformed or incomplete. "
                "Use the verified state below and include both current_node and visited this turn."
            )

        if self._model_claimed_current is not None:
            if self._model_claimed_current != self._ground_truth_current:
                corrections.append(
                    f"You stated your current node as '{self._model_claimed_current}', "
                    f"but the verified current node is '{self._ground_truth_current}'. "
                    f"Use the verified value going forward."
                )

        if self._model_claimed_visited is not None:
            gt_visited = self._ground_truth_visited or state.visited
            if self._model_claimed_visited != gt_visited:
                missing = gt_visited - self._model_claimed_visited
                extra = self._model_claimed_visited - gt_visited
                parts = []
                if missing:
                    parts.append(
                        f"you missed {sorted(missing)} from your visited list"
                    )
                if extra:
                    parts.append(
                        f"you incorrectly included {sorted(extra)} as visited"
                    )
                corrections.append(
                    f"Your visited set is inaccurate: {'; '.join(parts)}. "
                    f"The verified visited set is [{', '.join(str(n) for n in sorted(gt_visited))}]."
                )

        if corrections:
            self._correction_count += 1
            correction_block = "[CORRECTION] " + " ".join(corrections)
            return f"{base}\n{correction_block}"

        return base

    def record_model_output(self, state: TraversalState, reply: str) -> None:
        """Parse [MY_STATE] from model reply to detect discrepancies.

        Missing tags and partially parseable reports are recorded as explicit
        failures so SSV cannot silently collapse into the Registry condition.
        """
        self._model_claimed_current = None
        self._model_claimed_visited = None

        # Save ground truth AT recording time (Bug 1 fix: compare
        # the model's claim against the state when the claim was made,
        # not the state after the next move)
        self._ground_truth_current = state.current_node
        self._ground_truth_visited = set(state.visited)

        # Try to parse [MY_STATE]...[/MY_STATE]
        match = re.search(
            r"\[MY_STATE\](.*?)\[/MY_STATE\]", reply, re.DOTALL
        )
        if not match:
            self._last_report_status = "missing"
            self._verification_failure_count += 1
            self._report_statuses.append(self._last_report_status)
            return

        block = match.group(1)

        # Parse current_node
        current_match = re.search(r"current_node:\s*(\d+)", block)
        if current_match:
            self._model_claimed_current = int(current_match.group(1))

        # Parse visited list
        visited_match = re.search(r"visited:\s*\[([^\]]*)\]", block)
        if visited_match:
            visited_str = visited_match.group(1).strip()
            if visited_str:
                try:
                    self._model_claimed_visited = {
                        int(x.strip()) for x in visited_str.split(",")
                    }
                except ValueError:
                    self._model_claimed_visited = None
            else:
                self._model_claimed_visited = set()

        if self._model_claimed_current is None or self._model_claimed_visited is None:
            self._last_report_status = "malformed"
            self._verification_failure_count += 1
            self._report_statuses.append(self._last_report_status)
            return

        if (
            self._model_claimed_current != self._ground_truth_current
            or self._model_claimed_visited != self._ground_truth_visited
        ):
            self._last_report_status = "incorrect"
            self._verification_failure_count += 1
        else:
            self._last_report_status = "verified"
        self._report_statuses.append(self._last_report_status)

    @property
    def correction_count(self) -> int:
        """Number of corrections issued so far."""
        return self._correction_count

    @property
    def verification_failure_count(self) -> int:
        return self._verification_failure_count

    @property
    def report_statuses(self) -> list[str]:
        return list(self._report_statuses)

    @property
    def last_report_status(self) -> str:
        return self._last_report_status

    def reset_corrections(self) -> None:
        """Reset correction counter for a new instance."""
        self._correction_count = 0
        self._verification_failure_count = 0
        self._last_report_status = "not_recorded"
        self._report_statuses = []
        self._model_claimed_current = None
        self._model_claimed_visited = None
        self._ground_truth_current = None
        self._ground_truth_visited = None

    @property
    def name(self) -> str:
        # Frozen artifact ID: changing this would invalidate completed manifests
        # and split identical SSV observations across incompatible run IDs.
        return "vi"


# ── Factory ──────────────────────────────────────────────────

INJECTORS = {
    "raw": RawInjector,
    "recency_repeat": RecencyRepeatInjector,
    "registry": RegistryInjector,
    "vi": SSVInjector,
}

# Older result directories and scripts called SSV "full_sam". Keep this
# input-only mapping so they can be resumed/read, but never emit it in a new
# manifest, output path, or condition label.
LEGACY_INJECTOR_ALIASES = {"full_sam": "vi"}

# Compatibility imports for downstream notebooks. New code should use
# ``SSVInjector``; ``vi`` remains the stable serialized condition ID.
VIInjector = SSVInjector
FullSAMInjector = SSVInjector


def make_injector(
    condition: str, *, include_dfs_stack: bool = True, include_bfs_queue: bool = False
) -> BaseInjector:
    """Create a StateInjector by condition name.

    Args:
        condition: One of 'raw', 'recency_repeat', 'registry', or 'vi'.
            The legacy input alias 'full_sam' resolves to 'vi'.

    Returns:
        An instantiated injector.

    Raises:
        ValueError: If the condition name is unknown.
    """
    canonical_condition = LEGACY_INJECTOR_ALIASES.get(condition, condition)
    if canonical_condition != condition:
        warnings.warn(
            "'full_sam' is a legacy alias; use 'vi' (serialized ID for SSV)",
            DeprecationWarning,
            stacklevel=2,
        )
    if canonical_condition not in INJECTORS:
        available = ", ".join(INJECTORS.keys())
        raise ValueError(
            f"Unknown condition {condition!r}. Available: {available}"
        )
    return INJECTORS[canonical_condition](
        include_dfs_stack=include_dfs_stack, include_bfs_queue=include_bfs_queue
    )
