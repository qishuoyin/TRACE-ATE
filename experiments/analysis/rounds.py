"""Error for every pair of outcome and propensity budgets (Figure 4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.datasets import TraceBench
from experiments.sweeps.store import RunStore
from trace_ate.core.aipw import aipw

from .scoring import score

ORACLE = "oracle"


def budget_grid(output: Path | str, bench: TraceBench, *, domain: str = "source") -> pd.DataFrame:
    """RMSE for every pair of budgets. "oracle" stands for the true nuisances."""
    store = RunStore(output)
    truth = bench.source_truth if domain == "source" else bench.truth
    ates: dict[tuple, dict[int, list[float]]] = {}
    for task, run in store.runs():
        frame = pd.read_csv(store.run_dir(task, run) / "budgets.csv")
        budgets = {b: part.reset_index(drop=True) for b, part in frame.groupby("budget")}
        first = next(iter(budgets.values()))
        rows = np.load(bench.index_dir / f"indices_{domain}_sim_{task}.npy")
        budgets[ORACLE] = pd.DataFrame(bench.nuisance_truth(rows))
        for mu_budget, mu in budgets.items():
            for pi_budget, pi in budgets.items():
                ate = aipw(pi["pi"], mu["mu0"], mu["mu1"], first["T"], first["Y"])["ate"]
                ates.setdefault((mu_budget, pi_budget), {}).setdefault(task, []).append(ate)
    if not ates:
        raise ValueError(f"no completed run in {output}")
    grid = pd.Series({key: score(values, truth).rmse for key, values in ates.items()}).unstack()
    order = sorted(b for b in grid.index if b != ORACLE) + [ORACLE]
    return grid.loc[order, order].rename_axis(index="outcome budget", columns="propensity budget")
