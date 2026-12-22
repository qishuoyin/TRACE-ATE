"""The three learning steps of TRACE-Agent.

1. **Source learning.** For each arm, search for the context that predicts the source rows
   best. Apply it to every target row; the predictions are the source signal ``s_hat``.
2. **Shift diagnosis.** Split the target into folds. For each fold and arm, check on the
   rows outside the fold whether ``s_hat`` is good enough (:mod:`trace_ate.agent.gate`).
3. **Target adaptation.** If it is, use ``s_hat`` in the fold. If not, search on the rows
   outside the fold for a context that corrects ``s_hat``, and use its predictions.

No target row is predicted by a context that was learned from it (cross-fitting).

``transfer_arm`` replaces steps 2 and 3 by a simpler rule, for ablations; see
``TRANSFER_ARMS``. Files written to the run folder::

    contexts/          the learned contexts, as text
    s_hat.csv          the source signal
    gates.json         diagnosis and decision for every fold and arm
    learning_stats.json   settings and number of calls
    optim_logs/        every context tried, with its loss
    transcripts/       what the reflection agent did
    agents/            the rows each reflection agent could read
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import CancelledError
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np
import pandas as pd

from trace_ate.core.io import (
    atomic_write_csv,
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_text,
)

from .gate import (
    ARM_KEYS,
    ARMS,
    finite_or_none,
    gate_diagnostics_paragraph,
    impute,
    observed_base_rates,
    posterior_gate,
)
from .optimization import optimize_context
from .parallel import map_units
from .prediction import DEFAULT_MAX_TOKENS
from .prompts import seed_context
from .scoring import ContextReviser, ContextScorer, Predictor
from .seeds import (
    FOLD_SOURCE,
    NS_FOLD_SPLIT,
    NS_POOL_ORDER,
    NS_REFLECT,
    NS_SOURCE_SPLIT,
    derive_seed,
    rng,
)
from .splits import (
    make_folds,
    reserved_size,
    source_val_size,
    split_learn_val,
    target_val_size,
)
from .wordings import DEFAULT_WORDING, WORDINGS

log = logging.getLogger(__name__)

NUISANCES = ("pi", "mu0", "mu1")
MIN_SOURCE_ROWS = 16        # fewer source rows are rejected

# How a fold uses the source. ``gate`` is TRACE-Agent; the others are ablations.
TRANSFER_ARMS = {
    "gate": "reuse or correct the source signal, decided per fold and arm",
    "reuse": "always reuse the source signal",
    "transfer": "always correct the source signal",
    "target_only": "learn on target rows alone; the source is never read",
    "pooled": "learn on source and target rows pooled, without a source signal",
    "base_rate": "no learning; every query carries the observed base rates",
}
_WITH_SOURCE_SIGNAL = ("gate", "reuse", "transfer")


@dataclass
class LearningConfig:
    """Settings of the learning stage. ``TraceAgentOptions`` explains each of them."""

    transfer_arm: str = "gate"
    num_folds: int = 3
    posterior_margin: float = 0.01      # the paper's delta
    # Search for a context
    opt_rounds: int = 4
    opt_patience: int = 2
    max_accepted: int = 12
    minibatch: int = 64
    # Validation rows: a share of the available ones, up to a cap
    val_size: int = 48
    val_frac: float = 0.20
    src_val_cap: int = 128
    src_val_frac: float = 0.10
    # Limits on the LLM's output
    max_tokens: int = DEFAULT_MAX_TOKENS
    reflect_max_tokens: int = 8192
    reflect_max_tool_calls: int = 12
    prompt_wording: str = DEFAULT_WORDING
    # Reproduction of the paper's earlier runs
    reserve_size: int = 0
    source_send_reasoning: bool = True
    source_repair_calls: bool = True
    seed: int = 0
    n_workers: int = 1                  # changes speed only

    def __post_init__(self):
        if self.transfer_arm not in TRANSFER_ARMS:
            raise ValueError(f"transfer_arm must be one of {tuple(TRANSFER_ARMS)}, "
                             f"got {self.transfer_arm!r}")
        if self.prompt_wording not in WORDINGS:
            raise ValueError(f"prompt_wording must be one of {tuple(WORDINGS)}")
        if min(self.n_workers, self.opt_patience) < 1:
            raise ValueError("n_workers and opt_patience must be >= 1")
        if self.posterior_margin < 0:
            raise ValueError("posterior_margin must be >= 0")
        if self.reserve_size and self.transfer_arm != "target_only":
            raise ValueError("reserve_size is defined for transfer_arm='target_only' only")

    @property
    def uses_source_signal(self) -> bool:
        """Whether this variant learns and uses ``s_hat``."""
        return self.transfer_arm in _WITH_SOURCE_SIGNAL


@dataclass(frozen=True)
class SourceStage:
    """The result of step 1: a context per arm, and ``s_hat`` for every target row."""

    contexts: dict[str, str]
    s_hat: pd.DataFrame

    @classmethod
    def load(cls, run_dir: Path) -> SourceStage:
        """Read the source stage of an earlier run."""
        run_dir = Path(run_dir)
        return cls({arm: (run_dir / "contexts" / f"ctx_{arm}_source.md").read_text().strip()
                    for arm in ARMS}, pd.read_csv(run_dir / "s_hat.csv"))

    def aligned(self, target: pd.DataFrame) -> pd.DataFrame:
        """``s_hat`` in the row order of ``target``. Both must contain the same posts."""
        s_hat, wanted = self.s_hat, target["post_id"].astype(str)
        ids = s_hat["post_id"].astype(str)
        if ids.duplicated().any() or set(ids) != set(wanted):
            raise ValueError("s_hat does not cover the target rows one to one")
        columns = s_hat.set_index(ids)[[f"s_hat_{k}" for k in NUISANCES]]
        out = columns.reindex(wanted).reset_index(drop=True).astype(float)
        out.insert(0, "post_id", target["post_id"].to_numpy())
        return out


@dataclass
class LearningOutputs:
    """What the learning stage returns."""

    nuisances: pd.DataFrame     # one row per target post
    s_hat: pd.DataFrame         # empty when the arm uses no source signal
    gates: dict                 # diagnosis and decision for every fold and arm
    contexts: dict              # {arm: {"source": text, "per_fold": {fold: text}}}
    stats: dict = field(default_factory=dict)


@dataclass(frozen=True)
class _Unit:
    """One fold and arm, with the rows it learns from, validates on and predicts."""

    fold: int
    arm: str
    held: np.ndarray            # positions in the target frame
    learn: np.ndarray           # positions in the learning frame
    val: np.ndarray

    @property
    def label(self) -> str:
        return f"fold{self.fold}_{self.arm}"

    @property
    def gate_rows(self) -> np.ndarray:
        """All labelled rows outside the fold, on which the diagnosis is made."""
        return np.sort(np.concatenate([self.learn, self.val]))


@dataclass
class _Tally:
    """Counts LLM calls and unreadable replies, separately for each step."""

    calls: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    parse_failures: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    optimizer: dict[str, dict] = field(default_factory=dict)

    def add(self, stage: str, n_calls: int, n_failures: int) -> None:
        self.calls[stage] += n_calls
        self.parse_failures[stage] += n_failures

    def merge(self, other: _Tally) -> None:
        for stage, n in other.calls.items():
            self.add(stage, n, other.parse_failures[stage])
        self.optimizer.update(other.optimizer)

    def as_dict(self) -> dict:
        return {"calls": {**self.calls, "total": sum(self.calls.values())},
                "parse_failures": dict(self.parse_failures),
                "n_parse_failures_total": sum(self.parse_failures.values()),
                "optimizer": self.optimizer}


def _checked(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """A copy of the data, after checking its columns and labels."""
    missing = [c for c in ("post_id", "story", "T", "Y") if c not in df.columns]
    if missing:
        raise KeyError(f"{name} lacks required columns {missing}")
    for col in ("T", "Y"):
        if not df[col].isin([0, 1]).all():
            raise ValueError(f"{name}[{col!r}] must be binary with no missing values")
    if df.empty:
        raise ValueError(f"{name} is empty")
    return df.reset_index(drop=True).copy()


def _json_safe(obj: Any) -> Any:
    """Convert NumPy values to plain ones, and non-finite numbers to null."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return finite_or_none(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


class LearningStage:
    """Runs the three steps for one task."""

    def __init__(self, target: pd.DataFrame, source: pd.DataFrame | None, *, run_dir: Path,
                 backend, agent_client, agent_model: str, sampling, cfg: LearningConfig,
                 source_stage: SourceStage | None = None):
        if source is None and cfg.transfer_arm != "target_only":
            raise ValueError(f"transfer_arm={cfg.transfer_arm!r} needs a source frame")
        if source_stage is not None and not cfg.uses_source_signal:
            raise ValueError(f"{cfg.transfer_arm} does not use a source stage")
        self.cfg, self.run_dir = cfg, Path(run_dir)
        self.backend, self.agent_client = backend, agent_client
        self.agent_model, self.sampling = agent_model, sampling
        self.target = _checked(target, "target")
        self.source = None if source is None else _checked(source, "source")
        if self.target["post_id"].duplicated().any():
            raise ValueError("target has duplicate post_id values")
        self.source_stage = source_stage
        self.cancel = Event()
        self.tally = _Tally()
        self.learn_frame = self._learning_frame()
        # All splits are fixed before the first LLM call.
        self.folds = make_folds(len(self.target), cfg.num_folds, cfg.seed)
        self.units = list(self._plan_folds())
        self.source_splits = self._plan_source() if self._must_learn_source else {}

    @property
    def _must_learn_source(self) -> bool:
        return self.cfg.uses_source_signal and self.source_stage is None

    def run(self) -> LearningOutputs:
        """Learn, predict every target row, and save the results."""
        cfg = self.cfg
        self.run_dir.mkdir(parents=True, exist_ok=True)
        stage = self.source_stage
        if self._must_learn_source:
            stage = self._learn_source()
        s_hat = (stage.aligned(self.target) if stage else
                 pd.DataFrame(columns=["post_id", *(f"s_hat_{k}" for k in NUISANCES)]))
        if stage:
            for arm, ctx in stage.contexts.items():
                atomic_write_text(self.run_dir / "contexts" / f"ctx_{arm}_source.md", ctx + "\n")
        atomic_write_csv(self.run_dir / "s_hat.csv", s_hat)

        results = map_units(lambda unit: self._run_unit(unit, s_hat), self.units,
                            workers=cfg.n_workers, labels=[u.label for u in self.units],
                            cancel=self.cancel)
        return self._assemble(stage, s_hat, results)

    # Planning the splits
    def _learning_frame(self) -> pd.DataFrame:
        """The rows that folds learn from: the target, followed by the source for ``pooled``."""
        if self.cfg.transfer_arm != "pooled":
            return self.target
        # The source rows come last, so the positions of the target rows are unchanged.
        frame = pd.concat([self.target, self.source], ignore_index=True)
        if frame["post_id"].duplicated().any():
            raise ValueError("pooled: source and target share post_id values")
        return frame

    def _plan_folds(self) -> Iterator[_Unit]:
        """Choose the rows of every fold and arm."""
        cfg, n = self.cfg, len(self.target)
        for fold in range(cfg.num_folds):
            held = np.flatnonzero(self.folds == fold)
            rest = np.flatnonzero(self.folds != fold)
            # Based on the target rows in every variant, so all have the same search budget.
            n_val = target_val_size(rest.size, cap=cfg.val_size, fraction=cfg.val_frac)
            n_reserve = reserved_size(rest.size, cap=cfg.reserve_size)
            if cfg.transfer_arm == "pooled":
                rest = np.concatenate([rest, np.arange(n, len(self.learn_frame))])
            for arm_idx, arm in enumerate(ARMS):
                learn, val = split_learn_val(self.learn_frame, rest, arm, n_val,
                                             rng(cfg.seed, NS_FOLD_SPLIT, arm_idx, fold),
                                             n_reserve=n_reserve)
                if cfg.transfer_arm == "pooled":
                    # Mix source and target rows, which would otherwise be two separate blocks.
                    learn = rng(cfg.seed, NS_POOL_ORDER, arm_idx, fold).permutation(learn)
                unit = _Unit(fold, arm, held, learn, val)
                if (unit.gate_rows.size != rest.size - n_reserve
                        or np.setdiff1d(unit.gate_rows, rest).size
                        or np.intersect1d(unit.gate_rows, held).size):
                    raise AssertionError(f"{unit.label}: rows are not split cleanly")
                yield unit

    def _plan_source(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Split the source into learning and validation rows, for each arm."""
        cfg, n = self.cfg, len(self.source)
        if n < MIN_SOURCE_ROWS:
            raise ValueError(f"source has {n} rows; at least {MIN_SOURCE_ROWS} are needed")
        n_val = source_val_size(n, cap=cfg.src_val_cap, fraction=cfg.src_val_frac)
        return {arm: split_learn_val(self.source, np.arange(n), arm, n_val,
                                     rng(cfg.seed, NS_SOURCE_SPLIT, arm_idx))
                for arm_idx, arm in enumerate(ARMS)}

    # Tools shared by the steps
    @contextmanager
    def _tallied(self) -> Iterator[_Tally]:
        """A fresh counter for one piece of work, unless the run is being cancelled."""
        if self.cancel.is_set():
            raise CancelledError("learning stage cancelled")
        yield _Tally()

    def _predictor(self, arm: str, *, s_hat: pd.DataFrame | None = None) -> Predictor:
        """A predictor for ``arm``. With ``s_hat``, each query also shows the source signal."""
        return Predictor(self.backend, arm=arm, sampling=self.sampling,
                         max_tokens=self.cfg.max_tokens, seed_salt=self.cfg.seed,
                         cancel=self.cancel, s_hat=s_hat, transfer=s_hat is not None,
                         wording=self.cfg.prompt_wording)

    def _optimize(self, predictor: Predictor, seed_ctx: str, *, name: str, stage: str,
                  d_learn: pd.DataFrame, d_val: pd.DataFrame, fold: int,
                  streams: tuple[int, ...], tally: _Tally) -> str:
        """Search for a better context, starting from ``seed_ctx``, and return the best one.

        ``d_learn`` holds the rows the reflection agent may study, ``d_val`` the rows that decide
        which context is best. ``name`` labels the log files and ``stage`` the call counts.
        """
        cfg, arm = self.cfg, predictor.arm
        # The reflection agent can read the learning rows and nothing else.
        workdir = self.run_dir / "agents" / f"reflect_{name}"
        columns = ["post_id", "story",
                   *([f"s_hat_{k}" for k in NUISANCES] if predictor.options["transfer"] else []),
                   "T", "Y"]
        atomic_write_csv(workdir / f"d_learn_{arm}.csv", d_learn[columns])

        scorer = ContextScorer(predictor, d_val)
        reviser = ContextReviser(
            predictor, d_learn, agent_client=self.agent_client, agent_model=self.agent_model,
            workdir=workdir, minibatch=cfg.minibatch, rng=rng(*streams),
            max_tokens=cfg.reflect_max_tokens, max_tool_calls=cfg.reflect_max_tool_calls,
            seed_parts=(cfg.seed, NS_REFLECT, fold, ARMS.index(arm)),
            send_reasoning=cfg.source_send_reasoning or stage != "source",
            repair_calls=cfg.source_repair_calls or stage != "source")
        result = optimize_context(
            seed_ctx, score_fn=scorer, reflect_fn=reviser, max_rounds=cfg.opt_rounds,
            patience=cfg.opt_patience, max_accepted=cfg.max_accepted,
            log_path=self.run_dir / "optim_logs" / f"{name}.jsonl",
            seed=derive_seed(*streams), cancel=self.cancel)

        tally.add(f"{stage}_scoring", scorer.n_calls, scorer.n_parse_failures)
        tally.add(f"{stage}_minibatch", reviser.n_calls, reviser.n_parse_failures)
        best = finite_or_none(result.best_eval.mean_loss) if result.best_eval else None
        tally.optimizer[name] = {
            "stop_reason": result.stop_reason, "n_rounds": result.n_rounds,
            "n_accepted": result.n_accepted, "n_evals": scorer.n_evals,
            "best_mean_loss": best, "n_reflections": reviser.n_rounds,
            "n_reflections_without_context": reviser.n_no_context,
            "n_val": len(d_val), "n_learn": len(d_learn)}
        atomic_write_jsonl(self.run_dir / "transcripts" / f"reflect_{name}.jsonl",
                           [_json_safe(t) for t in reviser.transcripts])
        log.info("%s: %s after %d round(s), validation loss %s", name, result.stop_reason,
                 result.n_rounds, "n/a" if best is None else f"{best:.4f}")
        return result.best_ctx

    # Step 1: source learning
    def _learn_source(self) -> SourceStage:
        """Step 1: learn both source contexts and apply them to the target rows."""
        def learn(arm: str) -> tuple[str, _Tally]:
            learn_rows, val_rows = self.source_splits[arm]
            with self._tallied() as tally:
                ctx = self._optimize(
                    self._predictor(arm), seed_context(arm, wording=self.cfg.prompt_wording),
                    name=f"src_{arm}", stage="source", fold=FOLD_SOURCE, tally=tally,
                    d_learn=self.source.iloc[learn_rows].reset_index(drop=True),
                    d_val=self.source.iloc[val_rows].reset_index(drop=True),
                    streams=(self.cfg.seed, NS_SOURCE_SPLIT, ARMS.index(arm)))
            return ctx, tally

        def apply(arm: str) -> tuple[dict, _Tally]:
            with self._tallied() as tally:
                result = self._predictor(arm)(self.target, contexts[arm])
                tally.add("s_hat", result.n_calls, result.n_parse_failures)
            return result.values, tally

        contexts, values = {}, {}
        for arm, (ctx, tally) in zip(ARMS, self._map(learn, "source"), strict=True):
            contexts[arm] = ctx
            self.tally.merge(tally)
        for arm_values, tally in self._map(apply, "s_hat"):
            values.update(arm_values)
            self.tally.merge(tally)
        return SourceStage(contexts, pd.DataFrame(
            {"post_id": self.target["post_id"], **{f"s_hat_{k}": values[k] for k in NUISANCES}}))

    def _map(self, fn, stage: str) -> list:
        """Apply ``fn`` to both arms, in parallel if allowed."""
        return map_units(fn, ARMS, workers=self.cfg.n_workers, cancel=self.cancel,
                         labels=[f"{stage}:{arm}" for arm in ARMS])

    # Steps 2 and 3: shift diagnosis and target adaptation
    def _run_unit(self, unit: _Unit, s_hat: pd.DataFrame) -> dict:
        """Steps 2 and 3 for one fold and arm: decide, learn if needed, and predict."""
        cfg, arm, keys = self.cfg, unit.arm, ARM_KEYS[unit.arm]
        frame = self.learn_frame
        if cfg.uses_source_signal:
            frame = pd.concat([frame, s_hat.drop(columns="post_id")], axis=1)
        d_gate = frame.iloc[unit.gate_rows].reset_index(drop=True)
        d_held = self.target.iloc[unit.held].reset_index(drop=True)

        gate = (posterior_gate({k: d_gate[f"s_hat_{k}"] for k in keys}, d_gate, arm=arm,
                               margin=cfg.posterior_margin)
                if cfg.uses_source_signal else None)
        # One of "reuse_source", "transfer", "target_only", "pooled" or "base_rate".
        if cfg.transfer_arm == "gate":
            decision = gate["decision"]
        elif cfg.transfer_arm == "reuse":
            decision = "reuse_source"
        else:
            decision = cfg.transfer_arm

        ctx = None
        with self._tallied() as tally:
            if decision == "reuse_source":
                values = {k: s_hat[f"s_hat_{k}"].to_numpy()[unit.held] for k in keys}
            else:
                correct = decision == "transfer"
                predictor = self._predictor(arm, s_hat=s_hat if correct else None)
                ctx = seed_context(arm, transfer=correct, base_rates=decision == "base_rate",
                                   wording=cfg.prompt_wording)
                rates = observed_base_rates(d_gate) if decision == "base_rate" else None
                if correct:
                    words = WORDINGS[cfg.prompt_wording]
                    ctx += "\n\n" + gate_diagnostics_paragraph(gate, rows=words.rows,
                                                               group=words.group)
                if decision != "base_rate":
                    ctx = self._optimize(
                        predictor, ctx, name=unit.label, stage="fold", fold=unit.fold,
                        d_learn=frame.iloc[unit.learn].reset_index(drop=True),
                        d_val=frame.iloc[unit.val].reset_index(drop=True),
                        streams=(cfg.seed, NS_FOLD_SPLIT, ARMS.index(arm), unit.fold),
                        tally=tally)
                atomic_write_text(
                    self.run_dir / "contexts" / f"ctx_{arm}_fold{unit.fold}.md", ctx + "\n")
                result = predictor(d_held, ctx, base_rates=rates)
                tally.add("final_predict", result.n_calls, result.n_parse_failures)
                values = result.values
        return {"unit": unit, "values": values, "ctx": ctx, "tally": tally,
                "decision": decision, "record": {
                    "decision": decision, "gate": gate, "n_gate": len(d_gate),
                    "n_learn": unit.learn.size, "n_val": unit.val.size,
                    "n_held_out": unit.held.size}}

    # Output
    def _assemble(self, stage: SourceStage | None, s_hat: pd.DataFrame,
                  results: list[dict]) -> LearningOutputs:
        """Combine the folds into one table of nuisances and save the records."""
        cfg, n = self.cfg, len(self.target)
        raw = {k: np.full(n, np.nan) for k in NUISANCES}
        filled = {k: np.full(n, np.nan) for k in NUISANCES}
        decisions = {arm: np.full(n, "", dtype=object) for arm in ARMS}
        contexts = {arm: {"source": stage.contexts[arm] if stage else None, "per_fold": {}}
                    for arm in ARMS}
        gates: dict[str, Any] = {"transfer_arm": cfg.transfer_arm,
                                 "posterior_margin": cfg.posterior_margin,
                                 "num_folds": cfg.num_folds,
                                 "folds": {f: {} for f in range(cfg.num_folds)}}
        for result in results:
            unit = result["unit"]
            for key in ARM_KEYS[unit.arm]:
                raw[key][unit.held] = result["values"][key]
                filled[key][unit.held], _ = impute(result["values"][key])
            decisions[unit.arm][unit.held] = result["decision"]
            contexts[unit.arm]["per_fold"][unit.fold] = result["ctx"]
            gates["folds"][unit.fold][unit.arm] = result["record"]
            self.tally.merge(result["tally"])
        for key, column in filled.items():
            if not np.isfinite(column).all():
                raise AssertionError(f"cross-fitting left {key} without a prediction")

        nuisances = pd.DataFrame({
            **{c: self.target[c].to_numpy() for c in ("post_id", "T", "Y")}, "fold": self.folds,
            **filled, **{f"{k}_raw": raw[k] for k in NUISANCES},
            "source_pi": decisions["pi"], "source_mu": decisions["mu"]})
        stats = {"config": {k: v for k, v in asdict(cfg).items() if k != "n_workers"},
                 "n_source": 0 if self.source is None else len(self.source), "n_target": n,
                 "reused_source_stage": self.source_stage is not None, **self.tally.as_dict()}
        atomic_write_json(self.run_dir / "gates.json", _json_safe(gates))
        atomic_write_json(self.run_dir / "learning_stats.json", _json_safe(stats))
        return LearningOutputs(nuisances, s_hat, gates, contexts, stats)


def run_learning_stage(target: pd.DataFrame, source: pd.DataFrame | None = None,
                       **kwargs) -> LearningOutputs:
    """Run the three steps; the arguments are those of :class:`LearningStage`."""
    return LearningStage(target, source, **kwargs).run()
