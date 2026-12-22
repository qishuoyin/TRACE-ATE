"""Error by optimization budget (Figure 4), from a single long search.

With a budget of ``b`` rounds, the search returns the best context found in the first ``b``
rounds. A log of one long search thus holds the result for every shorter budget. This
module reads those contexts from the log and predicts the held-out rows with each of them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from trace_ate.agent.gate import ARM_KEYS, impute
from trace_ate.agent.llm import LLM
from trace_ate.agent.method import LLMMethod, TextTask
from trace_ate.agent.prediction import predict_rows
from trace_ate.core.aipw import aipw
from trace_ate.core.io import atomic_write_csv
from trace_ate.options import option

NUISANCES = ("pi", "mu0", "mu1")


@dataclass
class PromptRoundsOptions:
    """Error by optimization budget."""

    learned_from: str = option("", "output directory of a trace_agent sweep with "
                               "transfer_arm=target_only (or setting source_only)")
    budgets: list[int] = option([0, 1, 2, 4, 6, 8], "optimization budgets to evaluate")
    max_tokens: int = option(8192, "output budget of one prediction")


def contexts_by_budget(log: Path, budgets: list[int]) -> dict[int, str]:
    """The context that the search would have returned for each budget."""
    events = [json.loads(line) for line in log.read_text().splitlines()]
    scored = [e for e in events if e["event"] in ("seed_scored", "candidate_scored")]
    # If two contexts tie, min() returns the earlier one, and so does the search.
    return {b: min((e for e in scored if e["iter"] <= b), key=lambda e: e["mean_loss"])["ctx"]
            for b in budgets}


class PromptRounds(LLMMethod):
    """Predicts with the context of every budget and writes ``budgets.csv``."""

    name = "prompt_rounds"
    Options = PromptRoundsOptions

    def run(self, task: TextTask, run_dir: Path, seed: int, llm: LLM) -> dict[str, Any]:
        opts = self.options
        learned = Path(opts.learned_from) / run_dir.name
        saved = pd.read_csv(learned / "nuisances.csv")
        target, _ = task.frames()
        if saved["post_id"].astype(str).tolist() != target["post_id"].astype(str).tolist():
            raise ValueError(f"{learned} does not belong to task {task.id} ({task.setting})")

        last = max(opts.budgets)
        columns = {b: saved[["post_id", "T", "Y", "fold"]].assign(budget=b) for b in opts.budgets}
        for fold in sorted(saved["fold"].unique()):
            held = (saved["fold"] == fold).to_numpy()
            for arm, keys in ARM_KEYS.items():
                chosen = contexts_by_budget(learned / "optim_logs" / f"fold{fold}_{arm}.jsonl",
                                            opts.budgets)
                # The last context's predictions were already saved by the search.
                values = {chosen[last]: {k: saved.loc[held, k].to_numpy() for k in keys}}
                for budget, ctx in chosen.items():
                    if ctx not in values:
                        result = predict_rows(llm.backend, target[held], arm=arm, ctx=ctx,
                                              sampling=llm.sampling, max_tokens=opts.max_tokens,
                                              seed_salt=seed)
                        values[ctx] = {k: impute(result.values[k])[0] for k in keys}
                    for key in keys:
                        columns[budget].loc[held, key] = values[ctx][key]
        atomic_write_csv(run_dir / "budgets.csv", pd.concat(columns.values()))
        final = columns[last]
        return aipw(*(final[k] for k in (*NUISANCES, "T", "Y")))
