"""Further measures computed from saved predictions."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.datasets import TraceBench
from experiments.sweeps.store import RunStore
from trace_ate.core import AIPWPolicy, difference_in_means, ipw, outcome_regression
from trace_ate.core.aipw import Z_95, aipw

from .scoring import Score, score

NUISANCES = ("pi", "mu0", "mu1")


def load_nuisances(output: Path | str) -> Iterator[tuple[int, int, pd.DataFrame]]:
    """The saved predictions of every finished run, as ``(task, run, table)``."""
    store = RunStore(output)
    for task, run in store.runs():
        yield task, run, pd.read_csv(store.run_dir(task, run) / "nuisances.csv")


def with_rows(frame: pd.DataFrame, bench: TraceBench, task: int) -> pd.DataFrame:
    """Add the column ``row_id``, a post's position in ``posts.csv``, if it is missing."""
    if "row_id" in frame:
        return frame
    rows = bench.target_rows(task)
    if len(rows) != len(frame):
        raise ValueError(f"task {task}: {len(frame)} nuisance rows for {len(rows)} target rows")
    return frame.assign(row_id=rows)


def _policy(result: dict) -> AIPWPolicy:
    """How the run treated extreme propensities."""
    return AIPWPolicy(**result["policy"]) if "policy" in result else AIPWPolicy()


def _handled(frame: pd.DataFrame, policy: AIPWPolicy) -> tuple[np.ndarray, ...]:
    """The columns that AIPW averages, after clipping or trimming."""
    if policy.trim is not None:
        frame = frame[frame["pi"].between(policy.trim, 1 - policy.trim)]
    pi, mu0, mu1, t, y = (frame[c].to_numpy(float) for c in (*NUISANCES, "T", "Y"))
    return (pi if policy.clip is None else np.clip(pi, *policy.clip)), mu0, mu1, t, y


ESTIMATORS: dict[str, Callable] = {
    "AIPW": lambda pi, mu0, mu1, t, y: aipw(pi, mu0, mu1, t, y, clip=None)["ate"],
    "Outcome regression": lambda pi, mu0, mu1, t, y: outcome_regression(mu0, mu1),
    "IPW": lambda pi, mu0, mu1, t, y: ipw(pi, t, y, clip=None),
    "IPW (normalized)": lambda pi, mu0, mu1, t, y: ipw(pi, t, y, clip=None,
                                                             normalize=True),
}


def estimator_scores(output: Path | str, truth: dict[int, float]) -> dict[str, Score]:
    """Score AIPW, outcome regression and IPW, all computed from the same predictions."""
    store = RunStore(output)
    ates: dict[str, dict[int, list[float]]] = {name: {} for name in ESTIMATORS}
    for task, run, frame in load_nuisances(output):
        columns = _handled(frame, _policy(store.result(task, run)))
        for name, estimator in ESTIMATORS.items():
            ates[name].setdefault(task, []).append(float(estimator(*columns)))
    return {name: score(values, truth) for name, values in ates.items()}


def interval_coverage(output: Path | str, truth: dict[int, float]) -> dict[str, float]:
    """How often the 95% intervals contain the true effect, and how wide they are."""
    results = RunStore(output).results()
    ate, se = (np.array([r[k] for r in results], dtype=float) for k in ("ate", "se"))
    target = np.array([truth[r["task"]] for r in results])
    half = Z_95 * se
    return {"n_runs": len(results), "coverage": float(np.mean(np.abs(ate - target) <= half)),
            "mean_width": float(np.mean(2 * half))}


def pehe(output: Path | str, bench: TraceBench) -> dict[str, float]:
    """Error of the predicted effect of each single post.

    The true effects are differences of two 0/1 outcomes, so even perfect predictions of the
    probabilities would leave a large error. ``pehe_zero`` is the error of predicting no effect
    for anyone; compare with that.
    """
    errors: dict[int, list[tuple[float, float]]] = {}
    for task, _, frame in load_nuisances(output):
        tau = bench.effects(with_rows(frame, bench, task)["row_id"].to_numpy())
        predicted = (frame["mu1"] - frame["mu0"]).to_numpy(float)
        errors.setdefault(task, []).append((np.sqrt(np.mean((predicted - tau) ** 2)),
                                            np.sqrt(np.mean(tau ** 2))))
    per_task = np.array([np.mean(v, axis=0) for v in errors.values()])
    return {"pehe": float(per_task[:, 0].mean()), "pehe_zero": float(per_task[:, 1].mean())}


def nuisance_errors(output: Path | str, bench: TraceBench) -> dict[str, float]:
    """Mean squared errors of the propensity and of the outcome predictions."""
    rows = [squared_errors(with_rows(frame, bench, task), bench)
            for task, _, frame in load_nuisances(output)]
    return pd.concat(rows).mean().to_dict()


def squared_errors(frame: pd.DataFrame, bench: TraceBench) -> pd.DataFrame:
    """Squared errors of every row."""
    truth = bench.nuisance_truth(frame["row_id"].to_numpy())
    error = {k: (frame[k].to_numpy(float) - truth[k]) ** 2 for k in NUISANCES}
    treated = frame["T"].to_numpy() == 1
    return pd.DataFrame({"factual": np.where(treated, error["mu1"], error["mu0"]),
                         "counterfactual": np.where(treated, error["mu0"], error["mu1"]),
                         "propensity": error["pi"]}, index=frame.index)


def difference_in_means_ates(bench: TraceBench) -> dict[int, float]:
    """The unadjusted estimate for every task."""
    return {task: difference_in_means(*bench.observed(task)) for task in bench.ids}
