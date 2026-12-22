"""How methods are scored.

A method's estimate for a task is the median of its runs. Its score is the root mean squared
error (RMSE) over tasks. For the standard error, the tasks are drawn again with replacement
10,000 times; two methods are compared on the same draws. The paper has two exceptions:
PeerRead uses other draws (:func:`peerread_bootstrap`), and News a formula
(:func:`delta_method`).
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.sweeps.store import RunStore

N_RESAMPLES, SEED = 10_000, 2026


def load_ates(output: Path | str) -> dict[int, list[float]]:
    """All estimates of a sweep, as ``{task: [estimate of each run]}``."""
    ates: dict[int, list[float]] = {}
    for result in RunStore(output).results():
        ates.setdefault(result["task"], []).append(result["ate"])
    return ates


def medians(ates: Mapping[int, list[float]]) -> dict[int, float]:
    """The median estimate of every task."""
    return {task: float(np.median(values)) for task, values in sorted(ates.items())}


@lru_cache(maxsize=32)
def _resamples(n_tasks: int) -> np.ndarray:
    """The tasks in each bootstrap sample."""
    # Python's generator, not NumPy's, because the numbers in the paper were made with it.
    rng = random.Random(SEED)
    return np.array([rng.choices(range(n_tasks), k=n_tasks) for _ in range(N_RESAMPLES)])


def delta_method(errors: np.ndarray) -> float:
    """The standard error of the RMSE from a first-order approximation, without resampling."""
    squared = np.asarray(errors) ** 2
    return float(np.std(squared, ddof=1) / (2 * np.sqrt(len(squared) * np.mean(squared))))


class Bootstrap:
    """RMSE in every bootstrap sample. ``index`` holds the tasks of each sample."""

    def __init__(self, n_tasks: int, index: np.ndarray | None = None):
        self.index = _resamples(n_tasks) if index is None else index

    def standard_error(self, errors: np.ndarray) -> float:
        """The standard deviation of the RMSE over the samples."""
        return float(np.std(self.rmse(errors), ddof=1))

    def rmse(self, errors: np.ndarray) -> np.ndarray:
        """The RMSE of the errors in each sample."""
        return np.sqrt(np.mean(np.asarray(errors)[self.index] ** 2, axis=1))


def bootstrap(errors: np.ndarray) -> float:
    """The standard error of the RMSE, with the usual draws."""
    return Bootstrap(len(errors)).standard_error(errors)


def peerread_bootstrap(errors: np.ndarray) -> float:
    """The same with the 5,000 draws that the paper uses for PeerRead."""
    n = len(errors)
    index = np.random.default_rng(0).integers(0, n, size=(5000, n))
    return Bootstrap(n, index).standard_error(errors)


@dataclass(frozen=True)
class Score:
    """The accuracy of one method."""

    rmse: float
    se: float           # standard error of the RMSE
    mae: float
    n_tasks: int
    n_runs: int         # finished runs, over all tasks

    def __str__(self) -> str:
        return f"{self.rmse:.4f} ({self.se:.4f})"


@dataclass(frozen=True)
class Comparison:
    """The RMSE of ``a`` minus that of ``b``. A negative value favors ``a``."""

    difference: float
    low: float          # 95% interval
    high: float
    closer: int         # number of tasks on which a is closer to the truth
    n_tasks: int

    def __str__(self) -> str:
        return f"{self.difference:+.4f} [{self.low:+.4f}, {self.high:+.4f}]"


def _errors(ates: Mapping, truth: Mapping[int, float], tasks) -> np.ndarray:
    """The error of the median estimate for every task."""
    estimate = medians({k: np.atleast_1d(ates[k]) for k in tasks})
    return np.array([estimate[k] - truth[k] for k in tasks])


def score(ates: Mapping, truth: Mapping[int, float], *,
          standard_error: Callable[[np.ndarray], float] | None = None) -> Score:
    """Score estimates against the true effects; both are dictionaries by task.

    ``standard_error`` computes the standard error of the RMSE from the errors of all tasks.
    By default, it is the bootstrap.
    """
    if not ates:
        raise ValueError("nothing to score")
    tasks = sorted(ates)
    errors = _errors(ates, truth, tasks)
    return Score(rmse=float(np.sqrt(np.mean(errors ** 2))),
                 se=(standard_error or bootstrap)(errors),
                 mae=float(np.mean(np.abs(errors))), n_tasks=len(tasks),
                 n_runs=sum(np.size(v) for v in ates.values()))


def compare(a: Mapping, b: Mapping, truth: Mapping[int, float]) -> Comparison:
    """Compare two methods on the tasks that both have finished."""
    tasks = sorted(set(a) & set(b))
    if not tasks:
        raise ValueError("the two methods share no completed task")
    errors_a, errors_b = _errors(a, truth, tasks), _errors(b, truth, tasks)
    draws = Bootstrap(len(tasks))
    differences = np.sort(draws.rmse(errors_a) - draws.rmse(errors_b))
    k = round(0.025 * N_RESAMPLES)     # the 2.5% and 97.5% points of the sorted draws
    return Comparison(
        difference=float(np.sqrt(np.mean(errors_a ** 2)) - np.sqrt(np.mean(errors_b ** 2))),
        low=float(differences[k - 1]), high=float(differences[-k - 1]),
        closer=int(np.sum(np.abs(errors_a) < np.abs(errors_b))), n_tasks=len(tasks))
