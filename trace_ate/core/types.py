"""The data types that every method takes and returns.

A method receives a :class:`Task` (a source and a target :class:`Domain`) and returns
:class:`Nuisances`, its predictions of the propensity and the two outcome regressions.
:func:`trace_ate.core.aipw` turns those predictions into an :class:`ATEResult`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypedDict

import numpy as np


class ATEResult(TypedDict, total=False):
    """An estimated average treatment effect.

    ``ate`` is the estimate, ``se`` its standard error, and ``ci_low``/``ci_high`` the 95%
    interval. ``n`` is the number of rows averaged. The remaining counts say how many
    propensities were clipped, and how many rows were dropped for extreme propensities.
    """

    ate: float
    se: float
    ci_low: float
    ci_high: float
    n: int
    n_clipped_low: int
    n_clipped_high: int
    n_trimmed: int


@dataclass
class Domain:
    """One population: covariates ``X``, binary treatment ``T`` and outcome ``Y``.

    ``row_id`` identifies the rows in saved files; it defaults to 0, 1, 2, ...
    """

    X: np.ndarray
    T: np.ndarray
    Y: np.ndarray
    row_id: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.T = np.asarray(self.T).reshape(-1)
        self.Y = np.asarray(self.Y).reshape(-1)
        if not len(self.X) == len(self.T) == len(self.Y):
            raise ValueError(f"row counts differ: X={len(self.X)}, "
                             f"T={len(self.T)}, Y={len(self.Y)}")
        if self.row_id is None:
            self.row_id = np.arange(len(self.T))

    def __len__(self) -> int:
        return len(self.T)


@dataclass
class Task:
    """One problem: estimate the ATE of ``target``, with ``source`` as extra data.

    ``ate_true`` and ``source_ate_true`` are used only to score an estimate. No method
    reads them.
    """

    id: int
    source: Domain
    target: Domain
    ate_true: float | None = None
    source_ate_true: float | None = None


@dataclass
class Nuisances:
    """A method's predictions, one value per row.

    ``pi`` is the propensity P(T=1 | x). ``mu0`` and ``mu1`` are the expected outcomes without
    and with treatment. ``rows`` gives the position of each prediction in the target domain:
    methods that set rows aside to learn a projection make no prediction for them. ``info``
    holds diagnostics such as validation losses.
    """

    pi: np.ndarray
    mu0: np.ndarray
    mu1: np.ndarray
    rows: np.ndarray
    info: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("pi", "mu0", "mu1"):
            setattr(self, name, np.asarray(getattr(self, name)).reshape(-1))
        if not len(self.pi) == len(self.mu0) == len(self.mu1) == len(self.rows):
            raise ValueError("pi, mu0, mu1 and rows must have equal lengths")
