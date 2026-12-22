"""How the search scores a context and how it obtains a revised one.

:class:`ContextScorer` and :class:`ContextReviser` are the two functions that
:func:`~trace_ate.agent.optimization.optimize_context` calls.
"""

from __future__ import annotations

from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event

import numpy as np
import pandas as pd

from .gate import arm_labels, arm_probs, binary_log_loss, check_arm, impute
from .optimization import EvalResult
from .prediction import PredictResult, predict_rows
from .prompts import predictor_messages
from .reflection import run_reflection_agent
from .seeds import derive_seed
from .wordings import DEFAULT_WORDING, WORDINGS

WORST_K = 8                # rows shown to the reflection agent
STORY_CHARS = 800          # characters of a story shown in such a row


def _truncate(text, limit: int = STORY_CHARS) -> str:
    """Cut a story to ``limit`` characters and say how much was cut."""
    text = str(text)
    return text if len(text) <= limit else (
        text[:limit] + f" ...[truncated {len(text) - limit} chars]")


def worst_failures(rows: pd.DataFrame, values: dict[str, np.ndarray], arm: str,
                   k: int = WORST_K) -> list[dict]:
    """The ``k`` rows with the largest loss, as records the reflection agent can read."""
    raw = arm_probs(values, rows, arm)
    p, _ = impute(raw)
    y = arm_labels(rows, arm)
    loss = binary_log_loss(p, y)
    stories, treated = rows["story"].to_numpy(), rows["T"].to_numpy()
    records = []
    for rank, i in enumerate(np.argsort(-loss, kind="stable")[:k], start=1):
        record = {"example": rank, "story": _truncate(stories[i]),
                  "predicted": round(float(p[i]), 4), "actual": int(y[i]),
                  "loss": round(float(loss[i]), 4), "arm": arm}
        if arm == "mu":
            record["observed_arm"] = "mu1" if treated[i] == 1 else "mu0"
        record["label"] = "Y" if arm == "mu" else "T"
        if not np.isfinite(raw[i]):
            record["parse_failed"] = True
        records.append(record)
    return records


def predictor_description(arm: str, *, transfer: bool = False,
                          wording: str = DEFAULT_WORDING) -> str:
    """Describe to the reflection agent how its context will be used."""
    check_arm(arm)
    words = WORDINGS[wording]
    system, user = predictor_messages(
        arm, "<<< THE CONTEXT YOU ARE WRITING GOES HERE >>>",
        f"<<< {words.placeholder} >>>",
        s_hat={"pi": 0.5, "mu1": 0.5, "mu0": 0.5} if transfer else None,
        transfer=transfer, wording=wording)
    scored = ("the elicited pi against the true T (treatment assignment)"
              if arm == "pi" else
              "the elicited mu1 against Y on T==1 rows and mu0 against Y on "
              "T==0 rows")
    return (
        f"The predictor is ONE LLM call per {words.row} with a FIXED template; the only "
        "thing you can change is the context, which becomes the entire system "
        "message. Template:\n\n"
        f"[SYSTEM]\n{system}\n\n[USER]\n{user}\n\n"
        + ("(The source-model percentages above are illustrative; each query "
           f"carries that {words.row}'s real values.)\n\n" if transfer else "")
        + f"Scoring: mean binary log-loss of {scored}, on a held-out set of "
          f"{words.rows} you do not see. Lower is better, and calibration matters more "
          "than confident classification."
    )


class Predictor:
    """Predicts one arm for any rows under any context, with all other settings fixed."""

    def __init__(self, backend, *, arm: str, sampling, max_tokens: int, seed_salt: int,
                 cancel: Event, s_hat: pd.DataFrame | None = None, transfer: bool = False,
                 wording: str = DEFAULT_WORDING):
        self.backend, self.arm, self.cancel = backend, arm, cancel
        self.options = dict(sampling=sampling, max_tokens=max_tokens, seed_salt=seed_salt,
                            s_hat=s_hat, transfer=transfer, cancel=cancel, wording=wording)

    def __call__(self, rows: pd.DataFrame, ctx: str, **overrides) -> PredictResult:
        if self.cancel.is_set():
            raise CancelledError("learning unit cancelled")
        return predict_rows(self.backend, rows, arm=self.arm, ctx=ctx,
                            **{**self.options, **overrides})

    def loss(self, rows: pd.DataFrame, result: PredictResult) -> np.ndarray:
        """Log loss of every row's prediction."""
        p, _ = impute(arm_probs(result.values, rows, self.arm))
        return binary_log_loss(p, arm_labels(rows, self.arm))


class ContextScorer:
    """Scores contexts, always on the same validation rows."""

    def __init__(self, predictor: Predictor, d_val: pd.DataFrame):
        self.predictor, self.d_val = predictor, d_val
        self.n_evals = self.n_calls = self.n_parse_failures = 0

    def __call__(self, ctx: str) -> EvalResult:
        result = self.predictor(self.d_val, ctx)
        self.n_evals += 1
        self.n_calls += result.n_calls
        self.n_parse_failures += result.n_parse_failures
        loss = self.predictor.loss(self.d_val, result)
        return EvalResult(mean_loss=float(np.mean(loss)), per_row_loss=loss.tolist(),
                          n_calls=result.n_calls,
                          failures=worst_failures(self.d_val, result.values,
                                                  self.predictor.arm))


class ContextReviser:
    """Obtains a revised context.

    It applies the current context to a random batch of learning rows, then shows the worst
    predictions to the reflection agent and asks for a rewrite.
    """

    def __init__(self, predictor: Predictor, d_learn: pd.DataFrame, *, agent_client,
                 agent_model: str, workdir: Path, minibatch: int, rng: np.random.Generator,
                 max_tokens: int, max_tool_calls: int, seed_parts: tuple[int, ...],
                 send_reasoning: bool = True, repair_calls: bool = True):
        self.predictor, self.d_learn = predictor, d_learn
        self.agent = dict(client=agent_client, model=agent_model, workdir=Path(workdir),
                          sampling=predictor.options["sampling"], max_tokens=max_tokens,
                          max_tool_calls=max_tool_calls, cancel=predictor.cancel,
                          send_reasoning=send_reasoning, repair_calls=repair_calls,
                          arm=predictor.arm, wording=predictor.options["wording"])
        self.minibatch, self.rng, self.seed_parts = minibatch, rng, seed_parts
        self.description = predictor_description(
            predictor.arm, transfer=predictor.options["transfer"],
            wording=predictor.options["wording"])
        self.n_rounds = self.n_calls = self.n_parse_failures = self.n_no_context = 0
        self.transcripts: list[dict] = []

    def __call__(self, parent_ctx: str, _parent_eval: EvalResult) -> str | None:
        """Return a revised ``parent_ctx``, or None if the agent proposed nothing.

        The parent's score is not used: the agent is shown the worst rows of a fresh batch
        of learning rows, so the validation rows stay hidden from it.
        """
        size = min(self.minibatch, len(self.d_learn))
        rows = np.sort(self.rng.choice(len(self.d_learn), size=size, replace=False))
        batch = self.d_learn.iloc[rows].reset_index(drop=True)
        result = self.predictor(batch, parent_ctx)
        self.n_rounds += 1
        self.n_calls += result.n_calls
        self.n_parse_failures += result.n_parse_failures

        revised, transcript = run_reflection_agent(
            current_ctx=parent_ctx, predictor_description=self.description,
            failures=worst_failures(batch, result.values, self.predictor.arm),
            seed=derive_seed(*self.seed_parts, self.n_rounds), **self.agent)
        self.n_no_context += revised is None
        self.transcripts.append({
            "round": self.n_rounds, "arm": self.predictor.arm,
            "minibatch_post_ids": batch["post_id"].tolist(),
            "minibatch_mean_loss": float(np.mean(self.predictor.loss(batch, result))),
            "n_parse_failures": result.n_parse_failures,
            "produced_context": revised is not None, "transcript": transcript})
        return revised
