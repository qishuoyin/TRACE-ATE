"""Simulation from a factor model.

Covariates are ``x = B f + u``, with four hidden factors ``f`` and independent noise ``u``.
In the target, the loadings ``B``, the propensity, the outcome and the effect all differ from
the source. The average effect is 3 in the source and 4 in the target. The random draws
follow a fixed order, so the same settings always give the same data.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from trace_ate.core import Domain, Task, aipw

DEFAULT_ROOT = Path("data/simulation")
SOURCE_ATE, TARGET_ATE = 3.0, 4.0
N_FACTORS, N_COVARIATES = 4, 5      # factors, and covariates that affect treatment and outcome
COEFFICIENT_SEED = 42


# Shapes of a factor's effect on the outcome: each factor gets one of these, np.sin or
# np.arctan, at random.
def _identity(x):
    return x


def _abs(x):
    """``2|x| - 1``, which maps [-1, 1] onto [-1, 1]."""
    return 2 * np.abs(x) - 1


class _Coefficients:
    """The coefficients of the propensity, outcome and effect functions, drawn once."""

    def __init__(self) -> None:
        rng = np.random.RandomState(COEFFICIENT_SEED)

        def draw(scale, size):
            return rng.uniform(-scale, scale, size=size).astype(np.float32)

        self.alpha, self.phi = draw(0.3, N_FACTORS), draw(0.3, N_COVARIATES)
        self.beta, self.psi = draw(1, N_FACTORS), draw(1, N_COVARIATES)
        self.gamma, self.omega = draw(1, N_FACTORS), draw(1, N_COVARIATES)
        self.links = [rng.choice([_identity, np.sin, np.arctan, _abs]) for _ in range(N_FACTORS)]


COEF = _Coefficients()


def propensity(f, u, target: bool = False):
    """Probability of treatment, between 0.1 and 0.9."""
    eta = f[:, :N_FACTORS] @ COEF.alpha + u[:, :N_COVARIATES] @ COEF.phi
    if target:
        eta += 0.1 * f[:, 0] - 0.1 * f[:, 1]
    return 0.8 * (1 / (1 + np.exp(-eta))) + 0.1


def baseline(f, u, target: bool = False):
    """Expected outcome without treatment."""
    mu = u[:, :N_COVARIATES] @ COEF.psi
    for i, link in enumerate(COEF.links):
        mu += COEF.beta[i] * link(f[:, i])
    if target:
        mu += 0.5 * f[:, 0] - 0.5 * f[:, 1] + 0.2 * u[:, 0]
    return mu


def effect(f, u, target: bool = False):
    """Treatment effect of each row."""
    tau = 3 + f[:, :N_FACTORS] @ COEF.gamma + u[:, :N_COVARIATES] @ COEF.omega
    if target:
        tau += 1 + 0.3 * f[:, 0] - 0.1 * u[:, 5]
    return tau


def draw_domain(p: int, n: int, sigma_y: float, source_loadings=None):
    """Draw one population. Giving ``source_loadings`` makes it a target.

    Returns the observed data, the true nuisances, and the loadings.
    """
    is_target = source_loadings is not None
    if is_target:
        noise = np.random.normal(0.0, 0.1, size=(p, N_FACTORS)).astype(np.float32)
        B = source_loadings + noise
    else:
        B = np.random.uniform(-np.sqrt(3), np.sqrt(3), size=(p, N_FACTORS)).astype(np.float32)
    f = np.random.uniform(-1.0, 1.0, size=(n, N_FACTORS)).astype(np.float32)
    u = np.random.uniform(-1.0, 1.0, size=(n, p)).astype(np.float32)
    X = f @ B.T + u
    pi = propensity(f, u, is_target)
    T = np.random.binomial(1, pi, size=n)
    noise_y = np.random.normal(0.0, sigma_y, size=n).astype(np.float32)
    mu0, tau = baseline(f, u, is_target), effect(f, u, is_target)
    Y = mu0 + tau * T + noise_y
    observed = {"X": X, "T": T, "Y": Y}
    return observed, {"pi": pi, "mu0": mu0, "mu1": mu0 + tau}, B


def prepare_simulation(output_dir: Path | str = DEFAULT_ROOT, *,
                       p_values: Sequence[int] = (1000, 2500, 5000, 10000),
                       n_target_values: Sequence[int] = tuple(range(500, 5001, 500)),
                       n_source: int = 10000, sigma_y: float = 0.5,
                       repetitions: int = 100, seed: int = 2026) -> None:
    """Draw all data sets and write them to disk."""
    for p in p_values:
        np.random.seed(seed + p)
        folder = Path(output_dir) / f"p_{p}"
        folder.mkdir(parents=True, exist_ok=True)
        for rep in range(repetitions):
            observed, _, B = draw_domain(p, n_source, sigma_y)
            _save(folder / f"source_{rep}.npz", observed)
            for n_target in n_target_values:
                observed, truth, _ = draw_domain(p, n_target, sigma_y, source_loadings=B)
                _save(folder / f"target_{rep}_n_{n_target}.npz", {**observed, **truth})


def _save(path: Path, arrays: dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, **{k: v.astype(np.float32) for k, v in arrays.items()})


class Simulation:
    """The repetitions for one dimension ``p`` and one target size."""

    name = "simulation"

    def __init__(self, root: Path | str = DEFAULT_ROOT, p: int = 1000, n_target: int = 500):
        self.folder, self.n_target = Path(root) / f"p_{p}", n_target
        self.ids = sorted(int(f.stem.split("_")[1]) for f in
                          self.folder.glob(f"target_*_n_{n_target}.npz"))
        if not self.ids:
            raise FileNotFoundError(f"no draws with n_target={n_target} in {self.folder}; "
                                    "run `python -m experiments data simulation` (see README.md)")

    def load(self, task_id: int) -> Task:
        def read(name):
            with np.load(self.folder / name) as z:
                return Domain(z["X"], z["T"], z["Y"])

        return Task(task_id, read(f"source_{task_id}.npz"),
                    read(f"target_{task_id}_n_{self.n_target}.npz"), TARGET_ATE, SOURCE_ATE)

    @property
    def truth(self) -> dict[int, float]:
        """The target's average effect, which is the same in every repetition."""
        return dict.fromkeys(self.ids, TARGET_ATE)

    def oracle_ate(self, task_id: int) -> float:
        """AIPW with the true nuisances, the best that a method could do."""
        with np.load(self.folder / f"target_{task_id}_n_{self.n_target}.npz") as z:
            return aipw(*(z[k] for k in ("pi", "mu0", "mu1", "T", "Y")))["ate"]
