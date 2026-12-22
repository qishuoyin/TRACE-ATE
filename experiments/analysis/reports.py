"""One function per experiment, which turns its finished runs into tables and figures.

Nothing is launched here. Missing results appear as ``-``, so a report can be printed while
runs are still in progress.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import pandas as pd

from experiments.datasets import News, PeerRead, Simulation, TraceBench
from experiments.sweeps.store import RunStore

from . import diagnostics, figures
from . import estimators as choices
from . import gate as gates
from .noise import noise_floor
from .posterior_shift import posterior_shift as shift_checks
from .rounds import budget_grid
from .scoring import Score, compare, delta_method, load_ates, medians, peerread_bootstrap, score
from .selection import select_learning_rate, shift_threshold_curve

MISSING = "-"


@dataclass
class Context:
    """Where the runs and the data are, and where figures go."""

    outputs: Path
    data: Path = Path("data")           # the folder of all benchmarks
    figures: Path = Path("outputs/figures")
    files: list[Path] = field(default_factory=list)

    @cached_property
    def bench(self) -> TraceBench:
        """TRACE-Bench; ``data`` may be its own folder or the folder of all benchmarks."""
        return TraceBench(self.data if (self.data / "benchmark").is_dir()
                          else self.data / "tracebench")

    @property
    def truth(self) -> dict[int, float]:
        """The true target ATE of every task of TRACE-Bench."""
        return self.bench.truth

    def path(self, output: str) -> Path:
        """The folder of a sweep, given relative to ``outputs``."""
        return self.outputs / output

    def ates(self, output: str) -> dict[int, list[float]]:
        """All estimates of a sweep, by task."""
        return load_ates(self.path(output))

    def done(self, output: str) -> bool:
        """Whether a sweep has at least one finished run."""
        return next(RunStore(self.path(output)).runs(), None) is not None


@dataclass
class Table:
    """A table with a title and an explanation."""

    title: str
    frame: pd.DataFrame
    note: str = ""

    def markdown(self) -> str:
        """The table as Markdown."""
        frame = self.frame.map(_cell)
        rows = [list(frame.columns), ["---"] * frame.shape[1], *frame.to_numpy().tolist()]
        body = "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)
        return f"### {self.title}\n\n{body}\n" + (f"\n{self.note}\n" if self.note else "")


def _cell(value) -> str:
    """One cell as text: missing values as ``-``, other numbers with four decimals."""
    if isinstance(value, float):
        if pd.isna(value):
            return MISSING
        return f"{value:g}" if math.isinf(value) or value.is_integer() else f"{value:.4f}"
    return str(value)


def _score_text(ates: Mapping, truth: Mapping, **options) -> str:
    """RMSE and standard error; also the number of tasks, if some are missing."""
    if not ates:
        return MISSING
    result: Score = score(ates, truth, **options)
    missing = len(truth) - result.n_tasks
    return f"{result}" + (f" [{result.n_tasks}/{len(truth)} tasks]" if missing else "")


def _registry():
    """The module :mod:`experiments.registry`, which names the models and methods."""
    from experiments import registry  # here, because the registry imports this module

    return registry


def _tables(rows: list[dict], title: str, note: str = "") -> list[Table]:
    """A list with one table made of ``rows``."""
    return [Table(title, pd.DataFrame(rows), note)]


RMSE_NOTE = ("RMSE (bootstrap standard error) over tasks, using the median estimate of each "
             "task's runs.")


# Tables and figures of the paper
def main_llm(ctx: Context) -> list[Table]:
    """Table 1, top."""
    names = _registry()
    rows = [{"Model": label, **{title: _score_text(ctx.ates(f"{method}/{model}"), ctx.truth)
                                for method, title in names.LLM_METHODS.items()}}
            for model, label in names.MODELS.items()]
    dim = score(diagnostics.difference_in_means_ates(ctx.bench), ctx.truth)
    return _tables(rows, "ATE error of LLM methods",
                   f"{RMSE_NOTE} Difference in means scores {dim}.")


def _ml_table(ctx: Context, group: str, truth, title: str, note: str = RMSE_NOTE, **options
              ) -> list[Table]:
    """The error of every statistical method in one output group."""
    rows = [{"Method": label, "RMSE (SE)": _score_text(ctx.ates(f"{group}/{method}"), truth,
                                                         **options)}
            for method, label in _registry().ML_METHODS.items()]
    return _tables(rows, title, note)


def main_ml(ctx: Context) -> list[Table]:
    """Table 1, bottom."""
    return _ml_table(ctx, "bow", ctx.truth, "ATE error on bag-of-words features")


def late_chunk(ctx: Context) -> list[Table]:
    """Table 5."""
    rows = [{"Method": label, "Bag-of-words": _score_text(ctx.ates(f"bow/{method}"), ctx.truth),
             "Late-chunk embedding": _score_text(ctx.ates(f"late_chunk/{method}"), ctx.truth)}
            for method, label in _registry().ML_METHODS.items()]
    return _tables(rows, "ATE error by representation of the text", RMSE_NOTE)


def transfer_ablation(ctx: Context) -> list[Table]:
    """Table 2."""
    rows, ours, theirs = [], [], []
    for model, label in _registry().MODELS.items():
        a, b = f"trace_agent/{model}", f"trace_agent_target_only/{model}"
        ates_a, ates_b = ctx.ates(a), ctx.ates(b)
        both = ates_a and ates_b
        rows.append({"Model": label, "TRACE-Agent": _score_text(ates_a, ctx.truth),
                     "Target only": _score_text(ates_b, ctx.truth),
                     "Difference [95%]": compare(ates_a, ates_b, ctx.truth) if both else MISSING})
        if both:
            ours.append(ctx.path(a))
            theirs.append(ctx.path(b))
    tables = _tables(rows, "(a) ATE error with and without transfer",
                     f"{RMSE_NOTE} Differences are paired over tasks; negative favours transfer.")
    if ours:
        frame = gates.errors_by_decision(ours, theirs, ctx.bench)
        frame.insert(0, "Decision", frame.pop("decision") + ", " + frame.pop("quantity"))
        tables.append(Table("(b) Nuisance MSE by gate decision",
                            frame.map(lambda v: f"{v:.5f}" if isinstance(v, float) else v),
                            f"Pooled over {len(ours)} model(s). Outcome errors are against "
                            "realized binary outcomes, so most of their size is irreducible."))
    return tables


def prompt_rounds(ctx: Context) -> list[Table]:
    """Figure 4."""
    if not ctx.done("prompt_rounds/qwen3_4b"):
        return []
    grid = budget_grid(ctx.path("prompt_rounds/qwen3_4b"), ctx.bench)
    ctx.files += figures.budget_heatmap(grid, ctx.figures / "prompt_rounds")
    frame = grid.copy()
    frame.columns = [f"propensity {c}" for c in frame.columns]
    return [Table("Source ATE RMSE by optimization budget",
                  frame.rename_axis(None).reset_index(names="outcome budget"),
                  "'oracle' uses the true nuisances.")]


def posterior_shift(ctx: Context) -> list[Table]:
    """Appendix D.1."""
    by_task, by_topic = shift_checks(ctx.bench.root)
    return [Table("Source models on the target", by_task,
                  "`Correction` is the number to add to the logit of the source model, as an "
                  "average of absolute values over tasks. `Miscalibrated` counts the tasks where "
                  "observed and predicted counts differ by more than 2 standard errors. `source` "
                  "is measured on 300 held-out source posts."),
            Table("Variation of the errors between topics", by_topic,
                  "A value of 1 is what random error alone would give.")]


def estimator_choice(ctx: Context) -> list[Table]:
    """Table 4."""
    shares = {label: choices.framework_shares(ctx.path(f"plan_execute/{model}")).round(1)
              for model, label in _registry().MODELS.items() if ctx.done(f"plan_execute/{model}")}
    if not shares:
        return []
    frame = pd.DataFrame(shares).map(lambda v: f"{v:.1f}")
    return [Table("Estimator chosen by Plan-and-execute, % of runs",
                  frame.reset_index(names="Framework"),
                  "Read from each run's own description by keyword rules "
                  "(experiments/analysis/estimators.py). Check unusual descriptions by hand.")]


def hidden_states(ctx: Context) -> list[Table]:
    """Table 6, and the same runs with another way to choose the learning rate."""
    names = _registry()

    def output(model: str, method: str, choose: bool) -> str | None:
        """The run that is shown for one model and method."""
        if method == "finetune_lasso":
            return f"hidden/{model}/{method}"
        paths = {float(rate): f"hidden/{model}/lr_{rate}/{method}"
                 for rate in names.LEARNING_RATES}
        if not choose:
            return paths[1e-3]
        if not all(ctx.done(path) for path in paths.values()):
            return None
        return paths[select_learning_rate({rate: ctx.path(path) for rate, path in paths.items()},
                                          preferred=1e-3 if method.startswith("l1tcl") else 1e-4)]

    tables = []
    for choose, title, note in (
            (False, "ATE error on LLM hidden states, learning rate 0.001",
             "All neural networks use the learning rate 0.001."),
            (True, "ATE error on LLM hidden states, learning rate chosen by validation loss",
             "For every method and model, the learning rate (0.001 or 0.0001) is the one with "
             "the lower validation loss. Estimates of the effect play no part in the choice.")):
        rows = [{"Method": label, **{
            title: _score_text(ctx.ates(path) if path else {}, ctx.truth)
            for model, title in names.MODELS.items()
            for path in [output(model, method, choose)]}}
            for method, label in names.ML_METHODS.items()]
        rows.append({"Method": "TRACE-Agent (same LLM)", **{
            title: _score_text(ctx.ates(f"trace_agent/{model}"), ctx.truth)
            for model, title in names.MODELS.items()}})
        tables += _tables(rows, title, f"{RMSE_NOTE} {note}")
    return tables


def _by_output(ctx: Context, title: str, rows: Mapping[str, tuple[str, str]]) -> list[Table]:
    """One line for each run, given as ``{method: (text representation, output folder)}``."""
    return _tables([{"Method": method, "Text representation": text,
                     "RMSE (SE)": _score_text(ctx.ates(output), ctx.truth)}
                    for method, (text, output) in rows.items()], title, RMSE_NOTE)


def target_only(ctx: Context) -> list[Table]:
    """Table 7."""
    names = _registry()
    return _by_output(ctx, "ATE error with target data only", {
        "CausalBERT": ("Raw text", "text/causalbert_target"),
        **{label: ("Bag-of-words", f"bow/{method}")
           for method, label in names.TARGET_METHODS.items()},
        **{f"TRACE-Agent, {label}": ("Raw text", f"trace_agent_target_only/{model}")
           for model, label in names.MODELS.items()}})


def context_learning(ctx: Context) -> list[Table]:
    """Table 8."""
    rows = []
    for model in _registry().STUDY_MODELS:
        agent = f"trace_agent/{model}"
        reuse = MISSING
        if ctx.done(agent):
            sweep = gates.delta_sweep(ctx.path(agent), ctx.truth, grid=[-math.inf]).iloc[0]
            reuse = f"{sweep['rmse']:.4f} ({sweep['se']:.4f})"
        rows.append({"Foundation model": _registry().MODELS[model], "Always reuse source": reuse,
                     **{title: _score_text(ctx.ates(f"{name}/{model}"), ctx.truth)
                        for title, name in (("Fixed base rates", "trace_agent_base_rate"),
                                            ("Target only", "trace_agent_target_only"),
                                            ("TRACE-Agent", "trace_agent"))}})
    return _tables(rows, "ATE error of simpler ways to form contexts",
                   f"{RMSE_NOTE} The first column is computed from the source predictions saved "
                   "by TRACE-Agent.")


def pooled(ctx: Context) -> list[Table]:
    """Table 9."""
    return _by_output(ctx, "ATE error of training on source and target together", {
        **{label: ("Bag-of-words", f"bow/{method}")
           for method, label in _registry().POOLED_METHODS.items()},
        "CausalBERT (pooled)": ("Raw text", "text/causalbert_pooled"),
        "TRACE-NN": ("Bag-of-words", "bow/trace_nn"),
        "TRACE-NN, late-chunk": ("Qwen3 embeddings", "late_chunk/trace_nn"),
        "Pooled agent, Qwen3-4B": ("Raw text", "trace_agent_pooled/qwen3_4b"),
        "TRACE-Agent, Qwen3-4B": ("Raw text", "trace_agent/qwen3_4b")})


def _per_method(ctx: Context, compute: Callable[[Path], dict], *,
                with_target_only: bool = False) -> list[dict]:
    """Apply ``compute`` to every finished sweep of TRACE-Agent and the statistical methods."""
    names, rows = _registry(), []
    groups = [("trace_agent", "TRACE-Agent")]
    if with_target_only:
        groups.append(("trace_agent_target_only", "Target only"))
    for group, title in groups:
        rows += [{"Method": f"{title}, {label}", **compute(ctx.path(f"{group}/{model}"))}
                 for model, label in names.MODELS.items() if ctx.done(f"{group}/{model}")]
    rows += [{"Method": label, **compute(ctx.path(f"bow/{method}"))}
             for method, label in names.ML_METHODS.items() if ctx.done(f"bow/{method}")]
    return rows


def estimators(ctx: Context) -> list[Table]:
    """Table 10."""
    rows = _per_method(ctx, lambda path: {
        k: str(v) for k, v in diagnostics.estimator_scores(path, ctx.truth).items()})
    return _tables(rows, "ATE error by estimator, from the same predictions", RMSE_NOTE)


def gate_threshold(ctx: Context) -> list[Table]:
    """Table 11."""
    grid = [-math.inf, 0.0, 0.005, 0.01, 0.015, 0.02]
    columns, notes = {}, []
    for model in _registry().STUDY_MODELS:
        path, topup = ctx.path(f"trace_agent/{model}"), ctx.path(f"trace_agent_topup/{model}")
        if not ctx.done(f"trace_agent/{model}"):
            continue
        frame = gates.delta_sweep(path, ctx.truth, grid=grid,
                                  topup=topup if topup.exists() else None)
        columns[_registry().MODELS[model]] = [
            f"{row.rmse:.4f} ({row.se:.4f})" if row.available else MISSING
            for row in frame.itertuples()]
        if not frame["available"].all() and (note := _topup_note(path, topup, model)):
            notes.append(note)
    if not columns:
        return []
    thresholds = ["Always reuse", *(f"{delta:g}" for delta in grid[1:])]
    return [Table("ATE error by reuse threshold",
                  pd.DataFrame({"Threshold": thresholds, **columns}),
                  "\n\n".join([f"{RMSE_NOTE} Computed from the predictions of finished runs, "
                               "without new LLM calls.", *notes]))]


def _topup_note(path: Path, topup: Path, model: str, delta: float = 0.02) -> str:
    """The commands that would make larger thresholds available."""
    units = [u for u in gates.units_needing_correction(path, delta)
             if RunStore(topup).result(*u) is None]
    if not units:
        return ""
    by_run: dict[int, list[int]] = {}
    for task, run in units:
        by_run.setdefault(run, []).append(task)
    commands = "\n".join(
        "python -m experiments run trace_agent "
        f"--model-config experiments/configs/models/{model}.json "
        f"--transfer-arm transfer --reuse-source-from {path} "
        f"--tasks {','.join(map(str, tasks))} --run-ids {run} --output {topup}"
        for run, tasks in sorted(by_run.items()))
    return (f"Thresholds up to {delta} additionally need corrections for {len(units)} runs:\n\n"
            f"```bash\n{commands}\n```")


def shift_threshold(ctx: Context) -> list[Table]:
    """Table 12."""
    pooled_factors, separate = "bow/trace_nn", "bow/trace_nn_delta0"
    if not (ctx.done(pooled_factors) and ctx.done(separate)):
        return []
    curve = shift_threshold_curve(ctx.path(pooled_factors), ctx.path(separate),
                                  thresholds=(0, 0.006, 0.01, 0.012, 0.013, 1.0))
    reference = medians(ctx.ates(pooled_factors))
    rows = [{"Threshold": f"{threshold:g}", "Tasks using pooled factors": n,
             "RMSE (SE)": _score_text(ates, ctx.truth),
             "Minus always pooling [95%]": compare(ates, reference, ctx.truth)}
            for threshold, n, ates in curve]
    return _tables(rows, "TRACE-NN by covariance threshold", RMSE_NOTE)


PEERREAD_NOTE = ("RMSE (bootstrap standard error) over five draws of the outcomes. With so few "
                 "draws, the standard errors are rough.")


def _peerread_table(ctx: Context, title: str, rows: Mapping[str, str], note: str = PEERREAD_NOTE
                    ) -> Table:
    """One column for each shift. ``rows`` maps a label to a folder with ``{}`` for the shift."""
    frame = [{"Method": label, **{
        column: _score_text(ctx.ates("peerread/" + output.format(f"shift_{shift}")),
                            PeerRead(ctx.data / "peerread", shift).truth,
                            standard_error=peerread_bootstrap)
        for shift, column in _registry().SHIFTS.items()}} for label, output in rows.items()]
    return Table(title, pd.DataFrame(frame), note)


def peerread_llm(ctx: Context) -> list[Table]:
    """Table 13."""
    names = _registry()
    return [_peerread_table(ctx, "ATE error of LLM methods on PeerRead", {
        f"{names.LLM_METHODS[method]}, {names.MODELS[model]}": f"{{}}/{method}/{model}"
        for model in names.STUDY_MODELS for method in ("trace_agent", "direct_reading")})]


def peerread_ml(ctx: Context) -> list[Table]:
    """Table 14, and two methods with the settings used elsewhere."""
    names = _registry()
    labels = {**names.ML_METHODS, "fiddle_pooled": "FIDDLE (pooled)", **names.CAUSALBERT}
    same = {labels[m]: f"{{}}_same_settings/{m}" for m in ("trace_nn", "fiddle_target")}
    return [_peerread_table(ctx, "ATE error of statistical methods on PeerRead",
                            {label: f"{{}}/{method}" for method, label in labels.items()},
                            f"{PEERREAD_NOTE} For TRACE-NN and FIDDLE (target only), this table "
                            "uses 25 screened variables without the mechanism shift and 100 with "
                            "it, and propensities in [0.05, 0.95]."),
            _peerread_table(ctx, "The same two methods with the usual settings", same,
                            "25 screened variables, and propensities in [0.1, 0.9].")]


def simulation(ctx: Context) -> list[Table]:
    """Figure 5."""
    rows = []
    for folder in sorted(ctx.path("simulation").glob("p*_n*")):
        p, n = (int(part[1:]) for part in folder.name.split("_"))
        bench = Simulation(ctx.data / "simulation", p, n)
        estimates = {figures.ORACLE: {k: bench.oracle_ate(k) for k in bench.ids}}
        for method, label in _registry().ML_METHODS.items():
            estimates[label] = load_ates(folder / method)
        for label, ates in estimates.items():
            if ates:
                result = score(ates, bench.truth)
                rows.append({"method": label, "p": p, "n_target": n, "rmse": result.rmse,
                             "se": result.se, "repetitions": result.n_tasks})
    if not rows:
        return []
    frame = pd.DataFrame(rows)
    ctx.files += figures.simulation_panels(frame, ctx.figures / "simulation")
    return [Table("ATE error in the simulation", frame,
                  "RMSE over repetitions against the population ATE of 4.")]


def news(ctx: Context) -> list[Table]:
    """Table 15."""
    return _ml_table(ctx, "news", News(ctx.data / "news").truth, "ATE error on News",
                     "RMSE (standard error, by the delta method) over 50 data sets.",
                     standard_error=delta_method)


# Not in the paper
def intervals(ctx: Context) -> list[Table]:
    """Coverage and width of the 95% intervals."""
    rows = _per_method(ctx, lambda path: diagnostics.interval_coverage(path, ctx.truth))
    return _tables(rows, "95% interval coverage and width",
                   "The benchmark's truth is the effect among the sampled posts, while the "
                   "interval also covers sampling from a population. Coverage above 95% is "
                   "therefore expected.")


def unit_effects(ctx: Context) -> list[Table]:
    """Error of the predicted effect of each single post."""
    rows = _per_method(ctx, lambda path: diagnostics.pehe(path, ctx.bench),
                       with_target_only=True)
    return _tables(rows, "Unit-level effect error (PEHE)",
                   "Unit effects are differences of realized binary outcomes. Predicting zero "
                   "for everyone scores `pehe_zero`; compare against that.")


def gate(ctx: Context) -> list[Table]:
    """How often TRACE-Agent reuses the source signal."""
    frames = [gates.gate_statistics(ctx.path(f"trace_agent/{model}")).assign(Model=label)
              for model, label in _registry().MODELS.items() if ctx.done(f"trace_agent/{model}")]
    if not frames:
        return []
    frame = pd.concat(frames)
    return [Table("Gate decisions", frame[["Model", *(c for c in frame if c != "Model")]],
                  "`gain` is the base-rate log loss minus the source signal's log loss.")]


def noise(ctx: Context) -> list[Table]:
    """The error that remains because the treatment is random."""
    return [Table("Attainable error under redraws of the treatment", noise_floor(ctx.bench))]
