"""Choices that must not look at the true effects."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from experiments.sweeps.store import RunStore

from .scoring import load_ates


def validation_loss(output: Path | str) -> float:
    """Validation loss of the models that made the final predictions.

    Its scale differs between methods, so compare only settings of the same method.
    """
    losses = []
    for result in RunStore(output).results():
        # The model trained last is the one that made the final predictions.
        losses.append(sum(list(stages.values())[-1] for stages in result["val_loss"].values()))
    if not losses:
        raise ValueError(f"no completed run in {output}")
    return float(np.mean(losses))


def select_learning_rate(outputs: Mapping[float, Path], preferred: float) -> float:
    """The learning rate with the lowest validation loss; ``preferred`` if there is a tie."""
    losses = {rate: validation_loss(path) for rate, path in outputs.items()}
    return min(losses, key=lambda rate: (losses[rate], rate != preferred))


def shift_threshold_curve(always_pool: Path | str, never_pool: Path | str,
                          thresholds: Sequence[float] | None = None
                          ) -> list[tuple[float, int, dict[int, float]]]:
    """TRACE-NN's estimates for every threshold of its shift diagnosis.

    For each task there are only two possible results: with and without source factors. Two
    sweeps, one that always uses them and one that never does, therefore cover all thresholds.
    Returns ``(threshold, number of tasks that use them, estimates)`` for each threshold; by
    default, for all thresholds at which a decision changes.
    """
    pooled, separate = load_ates(always_pool), load_ates(never_pool)
    shift = {r["task"]: r["shift_gate"]["shift"] for r in RunStore(always_pool).results()}
    check = {r["task"]: r["shift_gate"]["shift"] for r in RunStore(never_pool).results()}
    if any(not np.isclose(shift[k], check.get(k, np.nan), rtol=1e-4) for k in shift):
        raise ValueError("the two sweeps reserved different rows; use the same seeds")
    curve = []
    for threshold in thresholds or [0.0, *sorted(shift.values())]:
        pools = {k: shift[k] <= threshold for k in shift}
        curve.append((threshold, sum(pools.values()),
                      {k: float(np.median((pooled if pools[k] else separate)[k]))
                       for k in shift}))
    return curve
