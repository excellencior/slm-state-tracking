"""Deterministic exact-size selection for judge reliability repeats."""

from __future__ import annotations

import random
from collections.abc import Iterable


DEFAULT_REPEAT_SEED = 20260921


def select_repeat_ids(
    blind_ids: Iterable[str],
    *,
    fraction: float = 0.10,
    seed: int = DEFAULT_REPEAT_SEED,
) -> set[str]:
    ids = sorted(set(blind_ids))
    if not 0 <= fraction <= 1:
        raise ValueError("repeat_fraction must be in [0, 1]")
    count = round(len(ids) * fraction)
    return set(random.Random(seed).sample(ids, count))
