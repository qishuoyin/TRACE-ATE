"""Predict nuisances with the LLM: one call per row, under a given context."""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .gate import ARM_KEYS
from .prompts import parse_predictor_json, predictor_messages
from .wordings import DEFAULT_WORDING

# Columns of the source signal are named s_hat_pi, s_hat_mu0 and s_hat_mu1.
S_HAT_PREFIX = "s_hat_"
# The nuisances that a query may show.
S_HAT_KEYS = ("pi", "mu0", "mu1")
# Room for a reasoning model, whose reasoning counts toward this limit.
DEFAULT_MAX_TOKENS = 8192


def row_seed(row_id: Any, seed_salt: int = 0) -> int:
    """The LLM's sampling seed for one post.

    It depends on the post and on ``seed_salt``, the seed of the run. Within a run, all
    contexts are thus compared under the same randomness.
    """
    base = zlib.crc32(str(row_id).encode("utf-8"))
    return int((base ^ (int(seed_salt) & 0xFFFFFFFF)) & 0x7FFFFFFF)


@dataclass
class PredictResult:
    """Predictions in the order of the rows; an unreadable reply gives NaN."""

    values: dict[str, np.ndarray]
    n_calls: int
    n_parse_failures: int
    raw: list[str | None] = field(default_factory=list)


def _s_hat_lookup(s_hat: pd.DataFrame) -> dict[Any, dict]:
    """The source signal of every post, by ``post_id``. Missing values are left out."""
    if "post_id" not in s_hat.columns:
        raise KeyError("s_hat frame must have a 'post_id' column for row alignment")
    cols: dict[str, str] = {}
    for col in s_hat.columns:
        key = col[len(S_HAT_PREFIX):] if col.startswith(S_HAT_PREFIX) else col
        if key in S_HAT_KEYS:
            cols[key] = col
    if not cols:
        raise KeyError(
            f"s_hat frame has no usable estimate column; expected any of "
            f"{[S_HAT_PREFIX + k for k in S_HAT_KEYS]} (or bare {list(S_HAT_KEYS)}), "
            f"got {list(s_hat.columns)}")

    pids = s_hat["post_id"].to_numpy()
    arrays = {key: pd.to_numeric(s_hat[col], errors="coerce").to_numpy(dtype=float)
              for key, col in cols.items()}
    out: dict[Any, dict] = {}
    for i, pid in enumerate(pids):
        entry = {key: float(arr[i]) for key, arr in arrays.items()
                 if np.isfinite(arr[i])}
        out[pid] = entry
    return out


def predict_rows(backend, rows: pd.DataFrame, *, arm: str, ctx: str,
                 sampling=None, max_tokens: int = DEFAULT_MAX_TOKENS,
                 json_mode: bool = True,
                 s_hat: pd.DataFrame | None = None,
                 transfer: bool = False, seed_salt: int = 0,
                 base_rates: dict | None = None, wording: str = DEFAULT_WORDING,
                 cancel=None) -> PredictResult:
    """Predict one arm for every row.

    Args:
        backend: where the prompts are sent.
        rows: data frame with ``post_id`` and ``story``.
        arm: ``"pi"`` or ``"mu"``.
        ctx: the context to predict under.
        s_hat: source signal to show in each query, if any.
        transfer: tell the model that the signal comes from another population.
        seed_salt: seed of the run; see :func:`row_seed`.
        wording: how the prompt describes the data.
    """
    if arm not in ARM_KEYS:
        raise ValueError(f"arm must be one of {sorted(ARM_KEYS)}, got {arm!r}")
    if "story" not in rows.columns:
        raise KeyError(f"rows must have a 'story' column, got {list(rows.columns)}")
    keys = ARM_KEYS[arm]
    n = len(rows)

    stories = rows["story"].astype(str).to_numpy()
    lookup = None
    pids = None
    if s_hat is not None:
        if "post_id" not in rows.columns:
            raise KeyError("rows must have a 'post_id' column when s_hat is given")
        lookup = _s_hat_lookup(s_hat)
        pids = rows["post_id"].to_numpy()

    prompts: list[tuple] = []
    for i in range(n):
        row_s_hat = None
        if lookup is not None:
            pid = pids[i]
            if pid not in lookup:
                raise KeyError(
                    f"s_hat frame does not cover post_id {pid!r}; "
                    "source predictions are needed for every row")
            row_s_hat = lookup[pid] or None
        prompts.append(predictor_messages(arm, ctx, stories[i],
                                          s_hat=row_s_hat, transfer=transfer,
                                          base_rates=base_rates, wording=wording))

    row_ids = (rows["post_id"].to_numpy() if "post_id" in rows.columns
               else np.arange(n))
    seeds = [row_seed(row_ids[i], seed_salt) for i in range(n)]
    if n:
        raw = backend.run_batch(prompts, max_tokens=max_tokens, json_mode=json_mode,
                                sampling=sampling, seeds=seeds, cancel=cancel)
    else:
        raw = []
    if len(raw) != n:
        raise RuntimeError(
            f"backend returned {len(raw)} replies for {n} prompts -- batches must "
            "preserve order and length")

    values = {k: np.full(n, np.nan, dtype=float) for k in keys}
    n_failures = 0
    for i, text in enumerate(raw):
        parsed = parse_predictor_json(text, arm)
        if parsed is None:
            n_failures += 1
            continue
        for k in keys:
            values[k][i] = float(parsed[k])
    return PredictResult(values=values, n_calls=n, n_parse_failures=n_failures, raw=raw)
