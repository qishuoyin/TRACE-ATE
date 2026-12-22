"""Causal estimators: from predicted nuisances to an average treatment effect.

Every method in this package ends with the same three predictions per row: the propensity
``pi`` and the outcome regressions ``mu0`` and ``mu1``. :func:`aipw` combines them and is
the estimator used in the paper. The others are simpler estimators to compare it with.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .types import ATEResult

Z_95 = 1.96
DEFAULT_CLIP = (0.1, 0.9)


@dataclass(frozen=True)
class AIPWPolicy:
    """How a method treats propensities close to 0 or 1.

    ``clip`` moves them into an interval and keeps every row. ``trim`` drops the rows whose
    propensity lies outside ``[trim, 1 - trim]``. TRACE clips; the external baselines trim.
    """

    clip: tuple[float, float] | None = field(default=DEFAULT_CLIP)
    trim: float | None = None


def _as_arrays(**arrays) -> dict[str, np.ndarray]:
    """Convert the inputs to float vectors; refuse unequal lengths and missing values."""
    out = {k: np.asarray(v, dtype=float).reshape(-1) for k, v in arrays.items()}
    lengths = {k: len(v) for k, v in out.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"input length mismatch: {lengths}")
    for name, values in out.items():
        n_bad = int((~np.isfinite(values)).sum())
        if n_bad:
            raise ValueError(
                f"{name!r} has {n_bad} non-finite value(s); fill in missing "
                "predictions before estimating the ATE")
    return out


def influence(pi, mu0, mu1, t, y) -> np.ndarray:
    """Each row's contribution to the AIPW estimate; their mean is the ATE."""
    return (mu1 - mu0
            + t * (y - mu1) / pi
            - (1.0 - t) * (y - mu0) / (1.0 - pi))


def aipw(pi, mu0, mu1, t, y, *, clip: tuple[float, float] | None = DEFAULT_CLIP,
         trim: float | None = None) -> ATEResult:
    """Augmented inverse propensity weighting, the doubly robust ATE estimator.

    The estimate is consistent if either the propensity or the outcome model is.

    Args:
        pi, mu0, mu1: predicted propensity and expected outcomes, one value per row.
        t, y: observed treatment and outcome of the same rows.
        clip: interval into which propensities are moved, or None.
        trim: drop rows with a propensity outside ``[trim, 1 - trim]``, or None.

    Returns:
        The estimate, its standard error, a 95% interval and row counts.
    """
    a = _as_arrays(pi=pi, mu0=mu0, mu1=mu1, t=t, y=y)
    n_trimmed = 0
    if trim is not None:
        if not 0.0 <= trim < 0.5:
            raise ValueError(f"trim must be in [0, 0.5), got {trim}")
        keep = (a["pi"] >= trim) & (a["pi"] <= 1.0 - trim)
        n_trimmed = int((~keep).sum())
        a = {k: v[keep] for k, v in a.items()}
    n = len(a["pi"])
    if n < 2:
        raise ValueError(f"need at least 2 rows to estimate an ATE, got {n}")

    p, low, high = a["pi"], 0, 0
    if clip is not None:
        lo, hi = float(clip[0]), float(clip[1])
        if not 0.0 < lo < hi < 1.0:
            raise ValueError(f"clip must satisfy 0 < low < high < 1, got {(lo, hi)}")
        low, high = int((p < lo).sum()), int((p > hi).sum())
        p = np.clip(p, lo, hi)
    elif np.any((p <= 0.0) | (p >= 1.0)):
        raise ValueError("propensities of 0 or 1 need clipping or trimming")

    psi = influence(p, a["mu0"], a["mu1"], a["t"], a["y"])
    ate = float(np.mean(psi))
    se = float(np.std(psi, ddof=1) / np.sqrt(n))
    return {"ate": ate, "se": se, "ci_low": ate - Z_95 * se,
            "ci_high": ate + Z_95 * se, "n": n, "n_clipped_low": low,
            "n_clipped_high": high, "n_trimmed": n_trimmed}


def outcome_regression(mu0, mu1) -> float:
    """ATE from the outcome models alone: the mean of ``mu1 - mu0``."""
    a = _as_arrays(mu0=mu0, mu1=mu1)
    return float(np.mean(a["mu1"] - a["mu0"]))


def ipw(pi, t, y, *, clip: tuple[float, float] | None = DEFAULT_CLIP,
        normalize: bool = False) -> float:
    """ATE from the propensity alone, by inverse propensity weighting.

    ``normalize=True`` makes the weights of each treatment group sum to one (Hajek).
    """
    a = _as_arrays(pi=pi, t=t, y=y)
    p = a["pi"] if clip is None else np.clip(a["pi"], *clip)
    w1, w0 = a["t"] / p, (1.0 - a["t"]) / (1.0 - p)
    if normalize:
        return float(np.sum(w1 * a["y"]) / np.sum(w1) - np.sum(w0 * a["y"]) / np.sum(w0))
    return float(np.mean(w1 * a["y"] - w0 * a["y"]))


def difference_in_means(t, y) -> float:
    """Mean outcome of the treated minus that of the untreated, with no adjustment."""
    a = _as_arrays(t=t, y=y)
    return float(a["y"][a["t"] == 1].mean() - a["y"][a["t"] == 0].mean())
