"""How accurate can an estimate be, given the randomness of the treatment?"""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.datasets import TraceBench


def noise_floor(bench: TraceBench, draws: int = 2000, seed: int = 2026) -> pd.DataFrame:
    """Draw the treatment again many times and score three simple estimators.

    One is the difference in means. The other two know the true propensity, and the last also
    knows the mean outcomes.
    """
    rng = np.random.default_rng(seed)
    names = ("Difference in means", "IPW, true propensity (normalized)",
             "AIPW, true propensity and arm means")
    errors = np.empty((len(names), len(bench.ids), draws))
    for i, task in enumerate(bench.ids):
        truth = bench.nuisance_truth(bench.target_rows(task))
        pi, y0, y1 = truth["pi"], truth["mu0"], truth["mu1"]
        t = rng.random((draws, len(pi))) < pi
        y, ate = np.where(t, y1, y0), np.mean(y1 - y0)
        w1, w0 = t / pi, ~t / (1 - pi)
        estimates = (
            (y * t).sum(1) / t.sum(1) - (y * ~t).sum(1) / (~t).sum(1),
            (w1 * y).sum(1) / w1.sum(1) - (w0 * y).sum(1) / w0.sum(1),
            np.mean(y1.mean() - y0.mean() + w1 * (y - y1.mean()) - w0 * (y - y0.mean()), axis=1))
        for j, estimate in enumerate(estimates):
            errors[j, i] = estimate - ate
    rmse = np.sqrt(np.mean(errors ** 2, axis=1))
    return pd.DataFrame({
        "estimator": names, "expected_rmse": np.sqrt(np.mean(errors ** 2, axis=(1, 2))),
        "rms_bias": np.sqrt(np.mean(errors.mean(axis=2) ** 2, axis=1)),
        "mean_sd": errors.std(axis=2, ddof=1).mean(axis=1),
        "rmse_p5": np.quantile(rmse, 0.05, axis=1), "rmse_p95": np.quantile(rmse, 0.95, axis=1)})
