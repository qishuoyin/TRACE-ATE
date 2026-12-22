"""TRACE-Agent, the method: learn contexts, predict the nuisances, estimate the effect."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from trace_ate.core.aipw import aipw
from trace_ate.core.io import atomic_write_csv
from trace_ate.options import option

from .learning import NUISANCES, TRANSFER_ARMS, LearningConfig, SourceStage, run_learning_stage
from .llm import LLM
from .method import LLMMethod, TextTask
from .wordings import WORDINGS


@dataclass
class TraceAgentOptions:
    """TRACE-Agent."""

    transfer_arm: str = option("gate", "how folds use the source signal; 'gate' is the "
                               "method, the rest are ablations", choices=tuple(TRANSFER_ARMS))
    posterior_margin: float = option(0.01, "gate threshold delta on the log-loss advantage")
    num_folds: int = option(3, "cross-fitting folds")
    opt_rounds: int = option(4, "context-optimization rounds")
    opt_patience: int = option(2, "stop after this many rounds without improvement")
    max_accepted: int = option(12, "accepted contexts per search")
    minibatch: int = option(64, "rows scored before each reflection")
    val_size: int = option(48, "cap on validation rows per fold and arm")
    val_frac: float = option(0.2, "validation share of the rows outside a fold")
    src_val_cap: int = option(128, "cap on source validation rows")
    src_val_frac: float = option(0.1, "validation share of the source")
    max_tokens: int = option(8192, "output budget of one prediction, reasoning included")
    reflect_max_tokens: int = option(8192, "output budget of one reflection turn")
    reflect_max_tool_calls: int = option(12, "tool calls per reflection")
    prompt_wording: str = option("reddit", "how prompts describe the data",
                                 choices=tuple(WORDINGS))
    reuse_source_from: str | None = option(
        None, "output directory of an earlier sweep whose source stage (contexts and "
              "s_hat) is reused instead of relearned")
    reserve_size: int = option(0, "with 'target_only', leave out up to this many rows per fold "
                                  "and arm, as some of the paper's runs did")
    source_send_reasoning: bool = option(True, "in the source stage, send the model's "
                                               "reasoning back with its tool calls")
    source_repair_calls: bool = option(True, "in the source stage, accept garbled tool names")
    unit_workers: int = option(3, "concurrent folds and arms within a run", scheduling=True)

    def learning_config(self, *, seed: int, arm: str) -> LearningConfig:
        """The subset of these options that the learning stage needs."""
        shared = {k: v for k, v in vars(self).items()
                  if k not in ("transfer_arm", "reuse_source_from", "unit_workers")}
        return LearningConfig(transfer_arm=arm, seed=seed, n_workers=self.unit_workers, **shared)


class TraceAgent(LLMMethod):
    """Estimates an average treatment effect from text with a frozen LLM.

    Example::

        llm = LLM.connect(ServerOptions(model="my-model", base_url="http://127.0.0.1:8000/v1"))
        agent = TraceAgent(llm, TraceAgentOptions())
        result = agent.estimate(target, source, run_dir="outputs/my_run")
        print(result["ate"], result["ci_low"], result["ci_high"])
    """

    name = "trace_agent"
    Options = TraceAgentOptions

    def estimate(self, target: pd.DataFrame, source: pd.DataFrame | None = None, *,
                 run_dir: Path, seed: int = 0, llm: LLM | None = None,
                 source_stage: SourceStage | None = None) -> dict[str, Any]:
        """Estimate the ATE of the target population.

        Args:
            target, source: data frames with the columns ``post_id``, ``story``, ``T`` and ``Y``,
                where ``T`` and ``Y`` are 0 or 1. Without a source, everything is learned on the
                target.
            run_dir: folder for the learned contexts, predictions and logs.
            seed: controls the data splits, the search and the LLM's sampling.
            llm: use this model instead of the one given at construction.
            source_stage: a finished source stage to reuse, which skips step 1.

        Returns:
            The estimate with its standard error and interval, and the decision of the shift
            diagnosis for every fold and arm.
        """
        llm = llm or self.llm
        arm = self.options.transfer_arm if source is not None else "target_only"
        out = run_learning_stage(
            target, source, run_dir=Path(run_dir), backend=llm.backend,
            agent_client=llm.client, agent_model=llm.model, sampling=llm.sampling,
            cfg=self.options.learning_config(seed=seed, arm=arm), source_stage=source_stage)
        atomic_write_csv(Path(run_dir) / "nuisances.csv", out.nuisances)
        estimate = aipw(*(out.nuisances[k] for k in (*NUISANCES, "T", "Y")))
        decisions = {fold: {a: unit["decision"] for a, unit in arms.items()}
                     for fold, arms in out.gates["folds"].items()}
        return {**estimate, "transfer_arm": arm, "decisions": decisions,
                "n_parse_failures": out.stats["n_parse_failures_total"]}

    def run(self, task: TextTask, run_dir: Path, seed: int, llm: LLM) -> dict[str, Any]:
        """Estimate one benchmark task; used by the experiments."""
        stage = None
        if self.options.reuse_source_from:
            stage = SourceStage.load(Path(self.options.reuse_source_from) / run_dir.name)
        return self.estimate(*task.frames(), run_dir=run_dir, seed=seed, llm=llm,
                             source_stage=stage)
