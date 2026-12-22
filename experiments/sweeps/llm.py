"""Sweeps with LLM methods, which read the posts as text."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from experiments.config import split_scheduling
from experiments.sweeps.prompt_rounds import PromptRounds
from trace_ate.agent.llm import LLM, ServerOptions
from trace_ate.agent.method import SETTINGS, LLMMethod, TextTask
from trace_ate.agent.trace_agent import TraceAgent
from trace_ate.baselines.direct_reading import DirectReading
from trace_ate.baselines.kir import KIR
from trace_ate.baselines.plan_execute import PlanExecute
from trace_ate.options import option

from .store import RunStore

log = logging.getLogger(__name__)

LLM_METHODS: dict[str, type[LLMMethod]] = {
    m.name: m for m in (TraceAgent, DirectReading, KIR, PlanExecute, PromptRounds)}


@dataclass
class LLMSweepOptions:
    """Tasks and runs."""

    setting: str = option("transfer", "transfer: source and target; target_only: target "
                          "alone; source_only: estimate the source ATE from the source alone",
                          choices=SETTINGS)
    seed: int = option(0, "base seed; run r of task k uses seed + 1000 k + r")
    runs: int = option(3, "independent runs per task", scheduling=True)
    run_ids: list[int] | None = option(None, "only these run indices, e.g. 0,2",
                                       scheduling=True)
    tasks: list[int] | None = option(None, "only these tasks, e.g. 1,4-6", scheduling=True)
    workers: int = option(1, "concurrent (task, run) units", scheduling=True)


def text_tasks(root: Path, sweep: LLMSweepOptions) -> list[TextTask]:
    """The task folders of a benchmark."""
    directory = Path(root) / "tasks"
    found = sorted(int(p.name[5:]) for p in directory.glob("task_*") if p.name[5:].isdigit())
    if not found:
        raise SystemExit(f"error: no tasks under {directory}; see README.md")
    missing = sorted(set(sweep.tasks or []) - set(found))
    if missing:
        raise SystemExit(f"error: no such task(s) under {directory}: {missing}")
    return [TextTask(k, directory / f"task_{k}", sweep.setting) for k in sweep.tasks or found]


def run_llm_sweep(name: str, options, server: ServerOptions, sweep: LLMSweepOptions, *,
                  data: Path, output: Path, force: bool = False) -> int:
    """Run every task and repetition that is not finished; return how many failed."""
    tasks = text_tasks(data, sweep)
    runs = sweep.run_ids if sweep.run_ids is not None else list(range(sweep.runs))
    core, scheduling = split_scheduling(options, server, sweep)
    store = RunStore(output).open(name, core, scheduling, force=force)
    units = [(task, run) for task in tasks for run in runs]
    todo = [(task, run) for task, run in units if store.result(task.id, run) is None]
    log.info("%s on %s: %d runs, %d already complete -> %s", name, server.model, len(units),
             len(units) - len(todo), output)
    if not todo:
        return 0

    llm = LLM.connect(server)
    method = LLM_METHODS[name](llm, options)

    def attempt(unit: tuple[TextTask, int]) -> bool:
        """Carry out one run; return whether it succeeded."""
        task, run = unit
        run_dir, meter, start = store.begin(task.id, run), llm.metered(), time.time()
        try:
            result = method.run(task, run_dir, sweep.seed + 1000 * task.id + run, meter)
        except Exception as exc:  # a failed run must not stop the others
            log.exception("task %d run %d failed: %s", task.id, run, exc)
            return False
        seconds = round(time.time() - start, 1)
        store.finish(task.id, run, {**result, "tokens": meter.backend.usage.as_dict(),
                                    "seconds": seconds})
        log.info("task %d run %d: ATE %+.4f (%.0fs)", task.id, run, result["ate"], seconds)
        return True

    try:
        method.prepare(list({task.id: task for task, _ in todo}.values()), Path(output))
        with ThreadPoolExecutor(max_workers=max(1, sweep.workers)) as pool:
            succeeded = list(pool.map(attempt, todo))
    finally:
        llm.backend.shutdown()
    return succeeded.count(False)
