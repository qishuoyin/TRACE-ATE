"""TRACE-Agent's shift diagnosis: how it decided, and what other thresholds would do."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.datasets import TraceBench
from experiments.sweeps.store import RunStore
from trace_ate.agent.gate import ARM_KEYS, impute
from trace_ate.core.aipw import aipw

from .diagnostics import NUISANCES, load_nuisances, squared_errors, with_rows
from .scoring import compare, score

DEFAULT_GRID = (-math.inf, -0.05, -0.02, -0.01, 0.0, 0.005, 0.01, 0.015, 0.02, math.inf)


def _cells(run_dir: Path) -> Iterator[tuple[int, str, dict]]:
    """The diagnosis of every fold and arm of one run."""
    gates = json.loads((run_dir / "gates.json").read_text())
    for fold, arms in gates["folds"].items():
        for arm, record in arms.items():
            yield int(fold), arm, record


def gate_statistics(output: Path | str) -> pd.DataFrame:
    """For each arm, how often the source signal was reused and how good it was."""
    store, rows = RunStore(output), []
    for task, run in store.runs():
        for _, arm, record in _cells(store.run_dir(task, run)):
            gate = record["gate"]
            rows.append({"arm": arm, "gain": gate["base_loss"] - gate["src_loss"],
                         "reused": record["decision"] == "reuse_source"})
    frame = pd.DataFrame(rows)
    return frame.groupby("arm").agg(
        cells=("gain", "size"), reused=("reused", "mean"), median_gain=("gain", "median"),
        pass_at_0=("gain", lambda g: (g >= 0).mean()),
        pass_at_0_05=("gain", lambda g: (g >= 0.05).mean())).reset_index()


def errors_by_decision(agent: Sequence[Path], target_only: Sequence[Path],
                       bench: TraceBench) -> pd.DataFrame:
    """Errors of TRACE-Agent and of target-only learning, by TRACE-Agent's decision.

    Both methods are compared on the same rows: those for which TRACE-Agent reused the source
    signal, and those for which it learned a correction.
    """
    parts = []
    for ours, theirs in zip(agent, target_only, strict=True):
        ours_runs = {(k, r): f for k, r, f in load_nuisances(ours)}
        theirs_runs = {(k, r): f for k, r, f in load_nuisances(theirs)}
        for key in sorted(set(ours_runs) & set(theirs_runs)):
            frame = with_rows(ours_runs[key], bench, key[0])
            other = with_rows(theirs_runs[key], bench, key[0])
            errors = {"TRACE-Agent": squared_errors(frame, bench),
                      "Target only": squared_errors(other, bench)}
            for quantity in ("factual", "counterfactual", "propensity"):
                decision = frame["source_pi" if quantity == "propensity" else "source_mu"]
                parts.append(pd.DataFrame({
                    "decision": np.where(decision == "reuse_source", "Reuse", "Relearn"),
                    "quantity": quantity, **{k: v[quantity] for k, v in errors.items()}}))
    if not parts:
        raise ValueError("the two sweeps share no completed run")
    return (pd.concat(parts).groupby(["decision", "quantity"])[["TRACE-Agent", "Target only"]]
            .mean().reset_index())


def _ate_at(run_dir: Path, topup_dir: Path | None, delta: float) -> tuple[float | None, dict]:
    """The estimate with threshold ``delta``, or None if it needs a context never learned."""
    frame = pd.read_csv(run_dir / "nuisances.csv")
    s_hat = pd.read_csv(run_dir / "s_hat.csv").set_index("post_id").loc[frame["post_id"]]
    topup = pd.read_csv(topup_dir / "nuisances.csv") if topup_dir else None
    if topup is not None and not topup[["post_id", "fold"]].equals(frame[["post_id", "fold"]]):
        raise ValueError(f"{topup_dir} does not use the same folds as {run_dir}")
    columns = {k: frame[k].to_numpy(float).copy() for k in NUISANCES}
    reused = {"pi": 0, "mu": 0}
    for fold, arm, record in _cells(run_dir):
        reuse = record["gate"]["src_loss"] <= record["gate"]["base_loss"] - delta
        reused[arm] += reuse
        was_reused = record["decision"] == "reuse_source"
        if reuse == was_reused:
            continue
        rows = (frame["fold"] == fold).to_numpy()
        for key in ARM_KEYS[arm]:
            if reuse:
                columns[key][rows] = impute(s_hat[f"s_hat_{key}"].to_numpy()[rows])[0]
            elif topup is not None:
                columns[key][rows] = topup[key].to_numpy(float)[rows]
            else:
                return None, reused
    return aipw(*columns.values(), frame["T"], frame["Y"])["ate"], reused


def units_needing_correction(output: Path | str, delta: float) -> list[tuple[int, int]]:
    """The runs that lack a correction they would need with threshold ``delta``."""
    store = RunStore(output)
    return [(task, run) for task, run in store.runs()
            if any(record["decision"] == "reuse_source"
                   and record["gate"]["src_loss"] > record["gate"]["base_loss"] - delta
                   for _, _, record in _cells(store.run_dir(task, run)))]


def delta_sweep(output: Path | str, truth: dict[int, float], *, topup: Path | str | None = None,
                grid: Sequence[float] = DEFAULT_GRID) -> pd.DataFrame:
    """Results of a finished sweep for other thresholds, without new LLM calls.

    With a lower threshold, more folds reuse the source signal, which is always saved. A higher
    one needs corrections that were not learned. They can be added by a second sweep with
    ``transfer_arm="transfer"`` and ``reuse_source_from``, given here as ``topup``. Thresholds
    that still lack a correction are listed as not available.
    """
    store = RunStore(output)
    base_delta = float(store.config["posterior_margin"])
    runs = list(store.runs())
    topup_store = RunStore(topup) if topup else None
    ates: dict[float, dict[int, list[float]] | None] = {}
    counts = {}
    for delta in sorted({*grid, base_delta}):
        per_task: dict[int, list[float]] | None = {}
        total = {"pi": 0, "mu": 0}
        for task, run in runs:
            extra = topup_store.run_dir(task, run) if topup_store else None
            if extra is not None and not (extra / "result.json").is_file():
                extra = None
            ate, reused = _ate_at(store.run_dir(task, run), extra, delta)
            total = {arm: total[arm] + reused[arm] for arm in total}
            if ate is None:
                per_task = None
                break
            per_task.setdefault(task, []).append(ate)
        ates[delta], counts[delta] = per_task, total
    rows = []
    for delta, per_task in ates.items():
        row = {"delta": delta, "available": per_task is not None}
        if per_task is not None:
            result, versus = score(per_task, truth), compare(per_task, ates[base_delta], truth)
            row |= {"reused_pi": counts[delta]["pi"], "reused_mu": counts[delta]["mu"],
                    "rmse": result.rmse, "se": result.se, "difference": versus.difference,
                    "low": versus.low, "high": versus.high}
        rows.append(row)
    return pd.DataFrame(rows)
