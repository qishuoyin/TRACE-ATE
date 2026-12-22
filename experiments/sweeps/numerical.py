"""Sweeps with statistical methods, which take a matrix of covariates."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from experiments.config import split_scheduling
from experiments.datasets import News, PeerRead, Simulation, TraceBench
from trace_ate.agent.seeds import derive_seed
from trace_ate.core import Nuisances, Task, aipw
from trace_ate.core.io import atomic_write_csv
from trace_ate.options import option

from .store import RunStore

log = logging.getLogger(__name__)


def _methods() -> dict[str, tuple[type, dict[str, Any]]]:
    """Each method's class, and the settings that distinguish it from others of that class."""
    # Imported here, so that the names below can be listed without PyTorch.
    from baseline_external.causalbert import CausalBERT
    from baseline_external.l1tcl import L1TCL
    from trace_ate.neural import Fiddle, TraceNN

    return {
        "trace_nn": (TraceNN, {"arch": "fast"}),
        "finetune_vanilla": (TraceNN, {"arch": "vanilla"}),
        "finetune_lasso": (TraceNN, {"arch": "lasso"}),
        "fiddle_source": (Fiddle, {"train": "source"}),
        "fiddle_target": (Fiddle, {"train": "target"}),
        "fiddle_pooled": (Fiddle, {"train": "pooled"}),
        "fiddle_source_ate": (Fiddle, {"train": "source", "evaluate": "source"}),
        "l1tcl_dragonnet": (L1TCL, {"network": "dragonnet"}),
        "l1tcl_tarnet": (L1TCL, {"network": "tarnet"}),
        "dragonnet_target": (L1TCL, {"network": "dragonnet", "train": "target"}),
        "tarnet_target": (L1TCL, {"network": "tarnet", "train": "target"}),
        "dragonnet_pooled": (L1TCL, {"network": "dragonnet", "train": "pooled"}),
        "tarnet_pooled": (L1TCL, {"network": "tarnet", "train": "pooled"}),
        "causalbert_target": (CausalBERT, {}),
        "causalbert_pooled": (CausalBERT, {"pooled": True}),
    }


# The names of the methods, as used on the command line; the keys of _methods().
NUMERICAL_METHODS = ("trace_nn", "finetune_vanilla", "finetune_lasso", "fiddle_source",
                     "fiddle_target", "fiddle_pooled", "fiddle_source_ate", "l1tcl_dragonnet",
                     "l1tcl_tarnet", "dragonnet_target", "tarnet_target", "dragonnet_pooled",
                     "tarnet_pooled", "causalbert_target", "causalbert_pooled")


@dataclass
class NumericalSweepOptions:
    """Benchmark, tasks and runs."""

    benchmark: str = option("tracebench", "which benchmark",
                            choices=("tracebench", "news", "simulation", "peerread"))
    features: str = option("bow", "TRACE-Bench covariates: a matrix in <data>/features, a "
                           ".npy path, or 'text'")
    groups: str = option("benchmark", "TRACE-Bench folder that lists the posts of each task; "
                         "'benchmark_bow' has sources chosen by word counts")
    p: int = option(1000, "simulation: covariate dimension")
    n_target: int = option(500, "simulation: target sample size")
    shift: float = option(0.0, "PeerRead: change of the treatment effect in the target")
    seeds: list[int] = option([2026], "training seeds; run r uses the r-th, cyclically (the "
                              "paper repeats one seed, so its runs differ only by GPU "
                              "nondeterminism)")
    seeding: str = option(
        "per_task", "per_task: independent seeds, so tasks can run in any order or in "
                    "parallel; stream: one random stream runs through all tasks of a run, as "
                    "in the paper's TRACE-Bench results", choices=("per_task", "stream"))
    save_nuisances: bool = option(True, "write nuisances.csv for every run")
    runs: int = option(1, "runs per task", scheduling=True)
    run_ids: list[int] | None = option(None, "only these run indices", scheduling=True)
    tasks: list[int] | None = option(None, "only these tasks, e.g. 1,4-6", scheduling=True)
    device: str = option("auto", "cpu, cuda, or auto", scheduling=True)


def config_class(method: str) -> type:
    """The options of a method."""
    return _methods()[method][0].config_class


def open_benchmark(sweep: NumericalSweepOptions, root: Path | None):
    """Open the chosen benchmark."""
    kwargs = {} if root is None else {"root": root}
    if sweep.benchmark == "news":
        return News(**kwargs)
    if sweep.benchmark == "simulation":
        return Simulation(p=sweep.p, n_target=sweep.n_target, **kwargs)
    if sweep.benchmark == "peerread":
        return PeerRead(shift=sweep.shift, features=sweep.features, **kwargs)
    return TraceBench(features=sweep.features, groups=sweep.groups, **kwargs)


def seed_everything(seed: int) -> None:
    """Seed NumPy's global generator and PyTorch."""
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)


def _plain(obj: Any) -> Any:
    """Convert NumPy values to plain ones for JSON."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_plain(v) for v in obj]
    return obj.item() if isinstance(obj, np.generic) else obj


def estimate(task: Task, nuisances: Nuisances, policy, *, on_source: bool = False) -> dict:
    """AIPW with a method's predictions and its rule for extreme propensities."""
    domain, rows = (task.source if on_source else task.target), nuisances.rows
    return aipw(nuisances.pi, nuisances.mu0, nuisances.mu1, domain.T[rows], domain.Y[rows],
                clip=policy.clip, trim=policy.trim)


def run_numerical_sweep(name: str, config, sweep: NumericalSweepOptions, *,
                        data: Path | None, output: Path, force: bool = False) -> int:
    """Run every task and repetition that is not finished; return how many failed."""
    cls, fixed = _methods()[name]
    config = replace(config, **fixed)
    on_source = getattr(config, "evaluate", "target") == "source"
    if name.startswith("causalbert"):
        sweep = replace(sweep, features="text")
    benchmark = open_benchmark(sweep, data)
    core, scheduling = split_scheduling(config, sweep)
    # Settings of the other benchmarks have no effect, so they are not recorded.
    used = {"tracebench": ("features", "groups"), "simulation": ("p", "n_target"),
            "peerread": ("features", "shift"), "news": ()}
    core = {k: v for k, v in core.items()
            if k in used[sweep.benchmark] or not any(k in names for names in used.values())}
    store = RunStore(output).open(name, core, scheduling, force=force)
    tasks = sweep.tasks or benchmark.ids
    unknown = sorted(set(tasks) - set(benchmark.ids))
    if unknown:
        raise SystemExit(f"error: no such task(s): {unknown}")
    estimator = cls(config, device=sweep.device)
    training_seed = getattr(benchmark, "training_seed", derive_seed)

    n_failed = 0
    for run in sweep.run_ids if sweep.run_ids is not None else range(sweep.runs):
        todo = [k for k in tasks if store.result(k, run) is None]
        if not todo:
            continue
        seed = sweep.seeds[run % len(sweep.seeds)]
        if sweep.seeding == "stream":
            todo = list(tasks)      # repeat from the first task, to get the same stream
            seed_everything(seed)
        for k in todo:
            if sweep.seeding == "per_task":
                seed_everything(training_seed(seed, run, k))
            task, run_dir, start = benchmark.load(k), store.begin(k, run), time.time()
            try:
                nuisances = estimator.fit(task)
                result = estimate(task, nuisances, estimator.policy, on_source=on_source)
            except ImportError:
                raise           # a missing package would fail in every run
            except Exception as exc:  # a failed run must not stop the others
                log.exception("task %d run %d failed: %s", k, run, exc)
                n_failed += 1
                continue
            if sweep.save_nuisances:
                domain, rows = (task.source if on_source else task.target), nuisances.rows
                atomic_write_csv(run_dir / "nuisances.csv", pd.DataFrame({
                    "row_id": domain.row_id[rows], "T": domain.T[rows], "Y": domain.Y[rows],
                    "pi": nuisances.pi, "mu0": nuisances.mu0, "mu1": nuisances.mu1}))
            store.finish(k, run, {**_plain(result), **_plain(nuisances.info),
                                  "policy": _plain(asdict(estimator.policy)),
                                  "seconds": round(time.time() - start, 1)})
            log.info("%s task %d run %d: ATE %+.4f", name, k, run, result["ate"])
    return n_failed
