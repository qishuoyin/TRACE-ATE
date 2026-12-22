"""Factor projections, and the check of whether source and target covariates agree."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import eigsh

# A covariance matrix with more entries than this is never built. Its eigenvectors
# and norms are computed from the data matrix, which is much smaller.
_MAX_DENSE_COVARIANCE = 2**31

START_VECTORS = ("fixed", "arpack")


class StartVectors:
    """The vectors from which the eigenvalue solver starts.

    The sign of an eigenvector is arbitrary and depends on the start vector, so a known start
    vector makes results reproducible. ``fixed`` uses the same vector every time. ``arpack``
    gives the vectors that the solver used by itself in SciPy 1.16 and earlier, one after the
    other. Some experiments in the paper were run that way. Later versions of SciPy start at
    random.
    """

    # The random numbers of LAPACK's xLARUV: x -> a x modulo 2^48, from the seed (1, 3, 5, 7),
    # whose four numbers are the 12-bit parts of one 48-bit state.
    _MULTIPLIER = 33952834046453
    _SEED = (1 << 36) + (3 << 24) + (5 << 12) + 7

    def __init__(self, kind: str = "fixed"):
        if kind not in START_VECTORS:
            raise ValueError(f"start vectors must be one of {START_VECTORS}, got {kind!r}")
        self.kind = kind
        self._state = self._SEED

    def next(self, p: int, dtype) -> np.ndarray:
        """The next start vector, with ``p`` entries."""
        if self.kind == "fixed":
            return np.random.default_rng(0).standard_normal(p).astype(dtype)
        states = np.empty(p, dtype=np.int64)
        for i in range(p):
            self._state = states[i] = self._state * self._MULTIPLIER % 2**48
        # LAPACK adds up four parts of 12 bits, which matters for rounding.
        uniform, scale = np.zeros(p, dtype=dtype), np.asarray(2.0**-12, dtype=dtype)
        for shift in (0, 12, 24, 36):
            uniform = scale * (((states >> shift) & 4095).astype(dtype) + uniform)
        return 2 * uniform - 1


def _leading_eigenvectors(cov: np.ndarray, r_bar: int, v0: np.ndarray) -> np.ndarray:
    """The ``r_bar`` leading eigenvectors of a covariance matrix."""
    _, vectors = eigsh(cov, r_bar, which="LM", v0=v0)
    return vectors


def _leading_eigenvectors_of_data(X: np.ndarray, r_bar: int) -> np.ndarray:
    """The leading eigenvectors of ``X.T @ X``, from an SVD of ``X``; no covariance is built."""
    n, p = X.shape
    if r_bar > min(n, p):
        raise ValueError(f"r_bar={r_bar} exceeds min(n, p)={min(n, p)} of the "
                         "rows reserved for the projection")
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    return vt[:r_bar].T


def projection_matrix(X: np.ndarray, r_bar: int,
                      start: StartVectors | None = None) -> np.ndarray:
    """Projection onto the ``r_bar`` main directions of ``X``, scaled by the square root of p."""
    n, p = X.shape
    start = start or StartVectors()
    if p * p > _MAX_DENSE_COVARIANCE:
        vectors = _leading_eigenvectors_of_data(X, r_bar)
    else:
        vectors = _leading_eigenvectors((X.T @ X) / n, r_bar, start.next(p, X.dtype))
    return vectors * np.sqrt(p)


@dataclass
class ProjectionGate:
    """The target projection, and the diagnosis that led to it."""

    projection: np.ndarray
    shift: float            # distance between the covariances, per dimension
    borrow: bool            # True if source rows were used as well


def gated_projection(X_target: np.ndarray, X_source: np.ndarray, r_bar: int,
                     delta: float, start: StartVectors | None = None) -> ProjectionGate:
    """Choose the covariance from which the target projection is learned.

    With ``S_Q`` the target covariance and ``S_A`` that of source and target rows together,
    the shift is ``||S_Q - S_A||_F / p``. If it is at most ``delta``, the projection is learned
    from ``S_A``, which has more data behind it; otherwise from ``S_Q``. So ``delta=0`` never
    uses the source and ``delta=inf`` always does.
    """
    n_q, p = X_target.shape
    n_p = X_source.shape[0]
    start = start or StartVectors()
    if p * p > _MAX_DENSE_COVARIANCE:
        only_target = None
        pooled = _leading_eigenvectors_of_data(np.vstack([X_target, X_source]), r_bar) * np.sqrt(p)
        # Expanding the squared norm leaves only products between rows, so the p x p
        # covariances are not needed.
        a, b = 1.0 / n_q - 1.0 / (n_q + n_p), 1.0 / (n_q + n_p)
        q, s = X_target.astype(np.float64), X_source.astype(np.float64)
        squared = (a * a * np.sum((q @ q.T) ** 2)
                   - 2.0 * a * b * np.sum((q @ s.T) ** 2)
                   + b * b * np.sum((s @ s.T) ** 2))
        distance = float(np.sqrt(max(squared, 0.0)))
    else:
        cov_p = (X_source.T @ X_source) / n_p
        cov_q = (X_target.T @ X_target) / n_q
        cov_a = (n_q * cov_q + n_p * cov_p) / (n_q + n_p)
        # Both are computed, whichever is used, to keep the order of the start vectors.
        only_target = projection_matrix(X_target, r_bar, start)
        pooled = _leading_eigenvectors(cov_a, r_bar, start.next(p, cov_a.dtype)) * np.sqrt(p)
        distance = float(np.linalg.norm(cov_q - cov_a, "fro"))
    shift = distance / p
    borrow = bool(shift <= delta)
    if not borrow and only_target is None:
        only_target = projection_matrix(X_target, r_bar)
    return ProjectionGate(pooled if borrow else only_target, shift, borrow)
