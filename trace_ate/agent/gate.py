"""Shift diagnosis: is the source signal good enough for the target?

:func:`posterior_gate` makes the decision for one fold and arm. The other functions
compute the prediction losses it compares.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

ARMS = ("pi", "mu")
# The nuisances that each arm predicts.
ARM_KEYS = {"pi": ("pi",), "mu": ("mu0", "mu1")}

EPS = 1e-6                 # keeps log losses finite
NAN_IMPUTE = 0.5           # used when a reply contains no valid probability


def check_arm(arm: str) -> None:
    """Raise an error unless ``arm`` is ``"pi"`` or ``"mu"``."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")


def binary_log_loss(p, y) -> np.ndarray:
    """Log loss of each probability against its 0/1 label."""
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def impute(p) -> tuple[np.ndarray, int]:
    """Replace missing predictions by 0.5; return the result and how many there were."""
    p = np.array(p, dtype=float, copy=True)
    bad = ~np.isfinite(p)
    p[bad] = NAN_IMPUTE
    return p, int(bad.sum())


def finite_or_none(v) -> float | None:
    """``v`` as a float, or None if it is not finite, since JSON has no such numbers."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def paired_loss_stats(loss_a, loss_b) -> dict:
    """Mean, standard error and z-value of ``loss_a - loss_b`` over the same rows."""
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    d = np.where(np.abs(d) < 1e-12, 0.0, d)
    n = int(d.size)
    mean = float(np.mean(d)) if n else float("nan")
    se = float(np.std(d, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    z = mean / se if (np.isfinite(se) and se > 0.0) else float("nan")
    return {"diff_mean": finite_or_none(mean), "diff_se": finite_or_none(se),
            "diff_z": finite_or_none(z), "n": n}


def arm_labels(rows: pd.DataFrame, arm: str) -> np.ndarray:
    """What an arm's predictions are compared with: ``T`` for ``pi``, ``Y`` for ``mu``."""
    check_arm(arm)
    col = "T" if arm == "pi" else "Y"
    if col not in rows.columns:
        raise KeyError(f"arm '{arm}' needs the '{col}' column; got {list(rows.columns)}")
    return rows[col].to_numpy(dtype=float)


def arm_probs(values: dict[str, np.ndarray], rows: pd.DataFrame, arm: str) -> np.ndarray:
    """The prediction that can be checked in each row.

    For ``mu`` this is ``mu1`` in treated rows and ``mu0`` in untreated ones, because only one
    of the two outcomes is observed.
    """
    check_arm(arm)
    if arm == "pi":
        return np.asarray(values["pi"], dtype=float)
    t = rows["T"].to_numpy()
    return np.where(t == 1, np.asarray(values["mu1"], dtype=float),
                    np.asarray(values["mu0"], dtype=float))


def _laplace_rate(y) -> float:
    """The share of ones, computed as (k+1)/(n+2) so that it is never exactly 0 or 1."""
    y = np.asarray(y, dtype=float)
    if y.size == 0:
        return NAN_IMPUTE
    return float((float(np.sum(y >= 0.5)) + 1.0) / (float(y.size) + 2.0))


def observed_base_rates(rows: pd.DataFrame) -> dict[str, Any]:
    """The target's average treatment and outcome rates, shown by the ``base_rate`` variant."""
    t, y = rows["T"].to_numpy(dtype=float), rows["Y"].to_numpy(dtype=float)
    rates: dict[str, Any] = {"n": int(t.size), "pi": float(np.mean(t))}
    for key, mask in (("mu1", t == 1), ("mu0", t == 0)):
        if mask.any():
            rates[key] = float(np.mean(y[mask]))
    return rates


def posterior_gate(s_hat_probs, labels, *, arm: str,
                   margin: float = 0.01) -> dict:
    """Decide whether one fold and arm can reuse the source signal.

    The signal is compared with the simplest alternative, predicting the average rate for
    everyone. It is reused if its log loss is lower by at least ``margin`` (delta in the
    paper). Otherwise a target correction is learned.

    Args:
        s_hat_probs: the source signal for the labelled rows outside the fold.
        labels: the ``T`` and ``Y`` of the same rows.

    Returns:
        The decision and the evidence behind it, as saved in ``gates.json``.
    """
    check_arm(arm)

    def _get(mapping, *names):
        for name in names:
            try:
                if name in mapping:
                    return np.asarray(mapping[name], dtype=float)
            except TypeError:
                continue
        raise KeyError(f"posterior_gate: missing any of {names} in {type(mapping).__name__}")

    t = _get(labels, "T")
    if arm == "pi":
        cells = [("pi", np.ones(t.shape, dtype=bool),
                  _get(s_hat_probs, "pi", "s_hat_pi"), t)]
    else:
        y = _get(labels, "Y")
        cells = [("mu1", t == 1, _get(s_hat_probs, "mu1", "s_hat_mu1"), y),
                 ("mu0", t == 0, _get(s_hat_probs, "mu0", "s_hat_mu0"), y)]

    cell_reports: list[dict] = []
    src_losses: list[np.ndarray] = []
    base_losses: list[np.ndarray] = []
    n_bad_total = 0

    for name, mask, probs, label in cells:
        p_cell_raw = probs[mask]
        y_cell = label[mask]
        if p_cell_raw.size == 0:
            cell_reports.append({"name": name, "n": 0, "mean_pred": None,
                                 "observed_rate": None, "base_rate": None,
                                 "src_loss": None, "base_loss": None})
            continue
        p_cell, n_bad = impute(p_cell_raw)
        n_bad_total += n_bad
        base_rate = _laplace_rate(y_cell)
        src = binary_log_loss(p_cell, y_cell)
        base = binary_log_loss(np.full(y_cell.shape, base_rate), y_cell)
        src_losses.append(src)
        base_losses.append(base)
        cell_reports.append({
            "name": name,
            "n": int(y_cell.size),
            "mean_pred": finite_or_none(np.mean(p_cell)),
            "observed_rate": finite_or_none(np.mean(y_cell)),
            "base_rate": finite_or_none(base_rate),
            "src_loss": finite_or_none(np.mean(src)),
            "base_loss": finite_or_none(np.mean(base)),
        })

    n_used = int(sum(c["n"] for c in cell_reports))
    if n_used == 0:
        raise ValueError(
            f"posterior_gate: arm '{arm}' has no rows to assess")

    src_all = np.concatenate(src_losses)
    base_all = np.concatenate(base_losses)
    src_loss = float(np.mean(src_all))
    base_loss = float(np.mean(base_all))
    paired = paired_loss_stats(src_all, base_all)
    decision = (
        "reuse_source" if src_loss <= base_loss - float(margin) else "transfer")
    return {
        "arm": arm,
        "n": n_used,
        "n_parse_failures": int(n_bad_total),
        "src_loss": finite_or_none(src_loss),
        "base_loss": finite_or_none(base_loss),
        "margin": float(margin),
        "decision": decision,
        "paired_src_vs_base": paired,
        "cells": cell_reports,
    }


def gate_diagnostics_paragraph(gate: dict, *, rows: str = "posts",
                               group: str = "community") -> str:
    """Describe the evidence in words, for the context that a correction starts from.

    ``rows`` and ``group`` are the words for the data and for a population.
    """
    if not gate:
        return ""
    lines = [
        f"Gate diagnostics measured on labelled {rows} from this TARGET "
        f"{group} (n={gate.get('n', 0)}), comparing the source model's "
        "estimates against the observed outcomes:"
    ]
    src, base = gate.get("src_loss"), gate.get("base_loss")
    if src is not None and base is not None:
        margin = float(gate.get("margin", 0.0))
        verdict = (
            f"They beat that baseline by the required {margin:.3f}."
            if gate.get("decision") == "reuse_source"
            else f"They did not beat that baseline by the required {margin:.3f}.")
        lines.append(
            f"- Source estimates score a mean log-loss of {src:.3f}, versus "
            f"{base:.3f} for a constant predictor that only knows this "
            f"{group}'s overall rate. {verdict}")
    for cell in gate.get("cells") or []:
        if not cell.get("n"):
            continue
        mean_pred, rate = cell.get("mean_pred"), cell.get("observed_rate")
        if mean_pred is None or rate is None:
            continue
        delta = (mean_pred - rate) * 100.0
        direction = "too high" if delta > 0 else "too low"
        lines.append(
            f"- {cell['name']}: the source model averages "
            f"{mean_pred * 100:.1f}% on these {cell['n']} {rows} while the "
            f"observed rate is {rate * 100:.1f}% -- {direction} by "
            f"{abs(delta):.1f} percentage points.")
    lines.append(
        f"Use these facts to correct the source estimates for this {group}; "
        "state the corrections you apply as concrete, checkable rules.")
    return "\n".join(lines)
