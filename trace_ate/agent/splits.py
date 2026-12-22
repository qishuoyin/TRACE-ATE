"""Random splits into folds, learning rows and validation rows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .gate import check_arm


def make_folds(n_rows: int, num_folds: int, seed: int) -> np.ndarray:
    """Assign every row to one of ``num_folds`` folds of nearly equal size."""
    if num_folds < 2:
        raise ValueError(f"cross-fitting needs num_folds >= 2, got {num_folds}")
    folds = np.arange(n_rows, dtype=int) % num_folds
    rng = np.random.default_rng(seed)
    rng.shuffle(folds)
    return folds


def _strata(rows: pd.DataFrame, arm: str) -> np.ndarray:
    """The group of each row, to be kept balanced in a split: ``T``, or ``T`` and ``Y``."""
    check_arm(arm)
    t = rows["T"].to_numpy(dtype=int)
    if arm == "pi":
        return t
    return t * 2 + rows["Y"].to_numpy(dtype=int)


def _stratified_take(strata: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n`` rows so that every group keeps its share."""
    total = int(strata.shape[0])
    n = int(max(0, min(n, total)))
    if n == 0:
        return np.zeros(0, dtype=int)
    if n == total:
        return np.arange(total, dtype=int)

    keys, inverse = np.unique(strata, return_inverse=True)
    groups = [np.nonzero(inverse == g)[0] for g in range(len(keys))]
    exact = np.array([n * len(g) / total for g in groups], dtype=float)
    alloc = np.floor(exact).astype(int)
    remainder = n - int(alloc.sum())
    if remainder > 0:
        # Rows left over by rounding go to the groups with the largest remainders.
        order = np.argsort(-(exact - alloc), kind="stable")
        for g in order[:remainder]:
            alloc[g] += 1
    picked: list[np.ndarray] = []
    for g, positions in enumerate(groups):
        k = int(min(alloc[g], len(positions)))
        if k:
            picked.append(rng.choice(positions, size=k, replace=False))
    if not picked:
        return np.zeros(0, dtype=int)
    return np.sort(np.concatenate(picked))


def split_learn_val(rows: pd.DataFrame, positions: np.ndarray, arm: str,
                    n_val: int, rng: np.random.Generator, *,
                    n_reserve: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Split ``positions`` into learning rows and ``n_val`` validation rows, balanced by group.

    ``n_reserve`` further rows are drawn and left out of both.
    """
    positions = np.asarray(positions, dtype=int)
    if positions.size < 2 + n_reserve:
        raise ValueError(f"need at least {2 + n_reserve} rows for a learning and a validation "
                         f"part, got {positions.size}")
    sub = rows.iloc[positions]
    strata = _strata(sub, arm)
    n_val = int(max(1, min(n_val, positions.size - 1 - n_reserve)))
    val_local = _stratified_take(strata, n_val, rng)
    rest_local = np.setdiff1d(np.arange(positions.size), val_local, assume_unique=False)
    if n_reserve:
        reserved = _stratified_take(strata[rest_local], n_reserve, rng)
        rest_local = np.delete(rest_local, reserved)
    return np.sort(positions[rest_local]), np.sort(positions[val_local])


def target_val_size(n_complement: int, *, cap: int, fraction: float) -> int:
    """Number of validation rows of one fold: a share of the rows outside it, up to a cap."""
    return max(1, min(cap, int(fraction * n_complement)))


def reserved_size(n_complement: int, *, cap: int) -> int:
    """Number of rows to leave out: a quarter of them, at least 20 and at most ``cap``."""
    return max(20, min(cap, n_complement // 4)) if cap else 0


def source_val_size(n_source: int, *, cap: int, fraction: float) -> int:
    """Number of source validation rows: a share, up to a cap and at most half of all rows."""
    return max(1, min(cap, max(1, int(fraction * n_source)), max(1, n_source // 2)))
