"""The search for a better context.

A pool of contexts starts with one seed. In each round:

1. Draw a parent from the pool. Contexts that are best on many validation rows are drawn
   more often.
2. Ask the reflection agent to rewrite it (``reflect_fn``).
3. Score the new context on the validation rows (``score_fn``).
4. Keep it if it has the lowest mean loss so far, or is the best on some rows. Then drop
   the contexts that are no longer best on any row.

The search returns the context with the lowest mean loss. It knows nothing about LLMs or
causal inference; both functions are supplied by :mod:`trace_ate.agent.scoring`. The idea
follows GEPA (reflective prompt evolution), in a simplified form.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Why a search stopped, as written to the log.
STOP_STATIC = "static"
STOP_MAX_ROUNDS = "max_rounds"
STOP_NO_IMPROVE = "no_mean_improvement"
STOP_MAX_ACCEPTED = "max_accepted"

# Why a proposed context was rejected, as written to the log.
REJECT_NO_PROPOSAL = "reflect_none"       # the agent proposed nothing
REJECT_EMPTY = "empty_candidate"          # the proposal was blank
REJECT_IDENTICAL = "identical_to_parent"  # the proposal equals its parent
REJECT_NOT_BETTER = "not_better"          # not the best on any row


@dataclass
class EvalResult:
    """The score of one context on the validation rows."""

    mean_loss: float                 # lower is better
    per_row_loss: list[float]        # in the order of the validation rows
    n_calls: int                     # LLM calls that the evaluation used
    # The worst-predicted rows. The search only logs how many there are.
    failures: list[dict] = field(default_factory=list)


# Scores a context on the validation rows.
ScoreFn = Callable[[str], EvalResult]
# Rewrites a context, given the context and its score; None if there is no proposal.
ReflectFn = Callable[[str, EvalResult], str | None]


@dataclass
class OptResult:
    """The best context, and how the search ended."""

    best_ctx: str
    best_eval: EvalResult | None   # None if max_rounds was 0
    n_calls_total: int
    n_accepted: int
    stop_reason: str    # 'static' | 'max_rounds' | 'no_mean_improvement' | 'max_accepted'
    log_path: Path | None
    n_rounds: int = 0                 # rounds that were run


@dataclass
class _Member:
    """A context in the pool, with its score."""

    ctx: str
    res: EvalResult


def _json_default(obj: Any) -> Any:
    """Let ``json`` write NumPy values and paths."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


class _EventLog:
    """The search log: one JSON object per line.

    It contains no timestamps, so two identical searches write identical logs.
    """

    def __init__(self, path: Path | None):
        self.path = path
        self._started = False

    def write(self, **event: Any) -> None:
        if self.path is None:
            return
        if not self._started:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            mode = "w"
            self._started = True
        else:
            mode = "a"
        with open(self.path, mode, encoding="utf-8") as fh:
            fh.write(json.dumps(event, default=_json_default) + "\n")


def _loss_matrix(pool: list[_Member]) -> np.ndarray:
    """Losses of the pool: one row per context, one column per validation row."""
    return np.asarray([m.res.per_row_loss for m in pool], dtype=float)


def _win_counts(pool: list[_Member]) -> np.ndarray:
    """For each context, the number of validation rows on which no other one is better."""
    losses = _loss_matrix(pool)
    row_min = losses.min(axis=0)
    return (losses == row_min).sum(axis=1).astype(int)


def _pool_snapshot(pool: list[_Member], wins: np.ndarray, context_ids: dict,
                   with_ctx: bool = False) -> list[dict]:
    """A summary of the pool for the log."""
    out = []
    for member, win in zip(pool, wins, strict=True):
        entry = {"ctx_id": context_ids[member.ctx], "wins": int(win),
                 "mean_loss": float(member.res.mean_loss)}
        if with_ctx:
            entry["ctx"] = member.ctx
        out.append(entry)
    return out


def _select_parent(pool: list[_Member], rng: np.random.Generator) -> tuple[int, np.ndarray]:
    """Draw a parent, with probability proportional to its win count plus one."""
    wins = _win_counts(pool)
    weights = wins.astype(float) + 1.0
    idx = int(rng.choice(len(pool), p=weights / weights.sum()))
    return idx, wins


def _acceptance(cand: EvalResult, pool: list[_Member]) -> tuple[str | None, list[int]]:
    """Decide whether a new context enters the pool.

    Returns the reason for accepting it, or None, and the rows on which it is the best.
    """
    losses = _loss_matrix(pool)
    best_mean = min(m.res.mean_loss for m in pool)
    beats_mean = float(cand.mean_loss) < float(best_mean)

    row_wins: list[int] = []
    if losses.shape[1] > 0:
        row_min = losses.min(axis=0)
        cand_rows = np.asarray(cand.per_row_loss, dtype=float)
        row_wins = [int(i) for i in np.nonzero(cand_rows < row_min)[0]]

    if beats_mean and row_wins:
        return "mean+row", row_wins
    if beats_mean:
        return "mean", row_wins
    if row_wins:
        return "row", row_wins
    return None, row_wins


def _prune(pool: list[_Member]) -> tuple[list[_Member], list[_Member]]:
    """Drop contexts that are best on no row, but always keep the one with the lowest mean."""
    wins = _win_counts(pool)
    means = np.asarray([m.res.mean_loss for m in pool], dtype=float)
    best_idx = int(np.argmin(means))
    kept, dropped = [], []
    for i, member in enumerate(pool):
        if wins[i] > 0 or i == best_idx:
            kept.append(member)
        else:
            dropped.append(member)
    return kept, dropped


def _validate_eval(res: EvalResult, expected_rows: int | None, label: str) -> None:
    """Raise an error if a score is incomplete or not finite."""
    if not isinstance(res, EvalResult):
        raise TypeError(f"{label}: score_fn must return an EvalResult, got {type(res).__name__}")
    if not np.isfinite(float(res.mean_loss)):
        raise ValueError(f"{label}: mean_loss must be finite, got {res.mean_loss!r}")
    try:
        rows = np.asarray(res.per_row_loss, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{label}: per_row_loss must be a flat sequence of floats ({exc})") from exc
    if rows.ndim != 1:
        raise ValueError(f"{label}: per_row_loss must be 1-D, got shape {rows.shape}")
    if not bool(np.all(np.isfinite(rows))):
        raise ValueError(f"{label}: per_row_loss contains non-finite entries")
    if expected_rows is not None and rows.size != expected_rows:
        raise ValueError(f"{label}: per_row_loss has {rows.size} entries, "
                         f"but there are {expected_rows} validation rows")
    if int(res.n_calls) < 0:
        raise ValueError(f"{label}: n_calls must be >= 0, got {res.n_calls}")


def optimize_context(seed_ctx: str, *, score_fn: ScoreFn, reflect_fn: ReflectFn,
                     max_rounds: int, patience: int = 2, max_accepted: int = 12,
                     log_path: Path | None = None, seed: int = 0,
                     cancel=None) -> OptResult:
    """Search for a context with a low validation loss.

    Args:
        seed_ctx: the context to start from.
        score_fn: scores a context on the validation rows.
        reflect_fn: rewrites a context, given its score. None means no proposal.
        max_rounds: number of rounds; 0 returns the seed without scoring it.
        patience: stop after this many rounds without a new lowest mean loss.
        max_accepted: stop after this many accepted contexts.
        log_path: where to write the search log.
        seed: controls which parents are drawn.
        cancel: event that stops the search early.
    """
    log_path = Path(log_path) if log_path is not None else None
    log = _EventLog(log_path)
    context_ids = {}

    def _ctx_id(ctx):
        return context_ids.setdefault(ctx, len(context_ids))

    # Without rounds, return the seed. This makes no LLM calls.
    if max_rounds <= 0:
        log.write(event="stop", stop_reason=STOP_STATIC, iter=0, n_calls_total=0,
                  n_accepted=0, n_evals=0, best_ctx_id=_ctx_id(seed_ctx),
                  best_ctx=seed_ctx, best_mean_loss=None, pool=[])
        return OptResult(seed_ctx, None, 0, 0, STOP_STATIC, log_path)

    rng = np.random.default_rng(seed)

    # Round 0: score the seed.
    seed_res = score_fn(seed_ctx)
    _validate_eval(seed_res, None, "seed evaluation")
    n_rows = len(seed_res.per_row_loss)
    n_calls_total = int(seed_res.n_calls)
    n_evals = 1
    pool: list[_Member] = [_Member(seed_ctx, seed_res)]
    # best_mean is always the lowest mean loss in the pool: a context that improves on it
    # is accepted, and pruning keeps it.
    best_mean = float(seed_res.mean_loss)
    log.write(event="seed_scored", iter=0, ctx_id=_ctx_id(seed_ctx), ctx=seed_ctx,
              mean_loss=float(seed_res.mean_loss), n_calls=int(seed_res.n_calls),
              n_calls_total=n_calls_total, n_rows=n_rows,
              n_failures=len(seed_res.failures))

    n_accepted = 0
    no_improve = 0        # rounds in a row without a new lowest mean loss
    rounds = 0

    while True:
        if cancel is not None and cancel.is_set():
            raise CancelledError("context optimization cancelled")
        if rounds >= max_rounds:
            stop_reason = STOP_MAX_ROUNDS
            break
        if no_improve >= patience:
            stop_reason = STOP_NO_IMPROVE
            break
        if n_accepted >= max_accepted:
            stop_reason = STOP_MAX_ACCEPTED
            break

        rounds += 1
        parent_idx, wins = _select_parent(pool, rng)
        parent = pool[parent_idx]
        selection = {"parent_index": parent_idx, "parent_ctx_id": _ctx_id(parent.ctx),
                     "pool_win_counts": _pool_snapshot(pool, wins, context_ids)}

        candidate = reflect_fn(parent.ctx, parent.res)
        if cancel is not None and cancel.is_set():
            raise CancelledError("context optimization cancelled")

        # No usable proposal: the round counts, but nothing needs scoring.
        if candidate is None or not str(candidate).strip():
            reason = REJECT_NO_PROPOSAL if candidate is None else REJECT_EMPTY
            no_improve += 1
            log.write(event="rejected", iter=rounds, reason=reason, ctx_id=None,
                      ctx=candidate, mean_loss=None, n_calls_total=n_calls_total,
                      no_improve_streak=no_improve, n_accepted=n_accepted,
                      **selection)
            continue
        if candidate == parent.ctx:
            no_improve += 1
            log.write(event="rejected", iter=rounds, reason=REJECT_IDENTICAL,
                      ctx_id=_ctx_id(candidate), ctx=candidate, mean_loss=None,
                      n_calls_total=n_calls_total,
                      no_improve_streak=no_improve, n_accepted=n_accepted,
                      **selection)
            continue

        # Score the proposal on the validation rows.
        cand_res = score_fn(candidate)
        _validate_eval(cand_res, n_rows, f"candidate evaluation at round {rounds}")
        n_calls_total += int(cand_res.n_calls)
        n_evals += 1
        log.write(event="candidate_scored", iter=rounds, ctx_id=_ctx_id(candidate),
                  ctx=candidate, mean_loss=float(cand_res.mean_loss),
                  n_calls=int(cand_res.n_calls), n_calls_total=n_calls_total,
                  n_failures=len(cand_res.failures), **selection)

        improved = float(cand_res.mean_loss) < best_mean
        if improved:
            best_mean = float(cand_res.mean_loss)
            no_improve = 0
        else:
            no_improve += 1

        reason, row_wins = _acceptance(cand_res, pool)
        if reason is None:
            log.write(event="rejected", iter=rounds, reason=REJECT_NOT_BETTER,
                      ctx_id=_ctx_id(candidate), ctx=candidate,
                      mean_loss=float(cand_res.mean_loss), n_calls_total=n_calls_total,
                      no_improve_streak=no_improve, n_accepted=n_accepted,
                      **selection)
            continue

        # Accepted: add it to the pool and drop the contexts it makes redundant.
        pool.append(_Member(candidate, cand_res))
        pool, dropped = _prune(pool)
        n_accepted += 1
        log.write(event="accepted", iter=rounds, ctx_id=_ctx_id(candidate),
                  ctx=candidate, mean_loss=float(cand_res.mean_loss), reason=reason,
                  row_wins=row_wins, n_accepted=n_accepted, n_calls_total=n_calls_total,
                  best_mean_loss=float(best_mean), no_improve_streak=no_improve,
                  pool_size=len(pool),
                  pruned=[{"ctx_id": _ctx_id(m.ctx), "mean_loss": float(m.res.mean_loss)}
                          for m in dropped],
                  pool_win_counts=_pool_snapshot(pool, _win_counts(pool), context_ids))

    best = min(pool, key=lambda m: m.res.mean_loss)  # the earliest one, if tied
    log.write(event="stop", stop_reason=stop_reason, iter=rounds, n_rounds=rounds,
              max_rounds=int(max_rounds), patience=int(patience),
              n_calls_total=n_calls_total, n_accepted=n_accepted, n_evals=n_evals,
              no_improve_streak=no_improve, best_ctx_id=_ctx_id(best.ctx),
              best_ctx=best.ctx, best_mean_loss=float(best.res.mean_loss),
              pool=_pool_snapshot(pool, _win_counts(pool), context_ids, with_ctx=True))
    return OptResult(best.ctx, best.res, n_calls_total, n_accepted, stop_reason,
                     log_path, rounds)
