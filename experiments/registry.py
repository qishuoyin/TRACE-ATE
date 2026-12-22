"""The list of all experiments.

Each :class:`Experiment` is a set of runs and a function that turns them into tables. A
:class:`Run` is one ``python -m experiments run`` command. Experiments that need the same
run share its output folder, so it is computed once.
"""

from __future__ import annotations

import shlex
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from experiments.analysis import reports

MODELS = {"deepseek_v4": "DeepSeek-V4-Flash", "gpt_oss_120b": "GPT-OSS-120B",
          "qwen36_27b": "Qwen3.6-27B", "gemma4_12b": "Gemma-4-12B",
          "gpt_oss_20b": "GPT-OSS-20B", "qwen3_4b": "Qwen3-4B"}
LLM_METHODS = {"direct_reading": "Direct estimation", "kir": "KIR",
               "plan_execute": "Plan-and-execute", "trace_agent": "TRACE-Agent"}
ML_METHODS = {"l1tcl_dragonnet": "l1-TCL (DragonNet)", "l1tcl_tarnet": "l1-TCL (TARNet)",
              "finetune_lasso": "Finetune LASSO", "finetune_vanilla": "Finetune Vanilla-NN",
              "fiddle_source": "FIDDLE (source only)", "fiddle_target": "FIDDLE (target only)",
              "trace_nn": "TRACE-NN"}
TARGET_METHODS = {"fiddle_target": "FIDDLE (target only)", "tarnet_target": "TARNet (target only)",
                  "dragonnet_target": "DragonNet (target only)"}
POOLED_METHODS = {"fiddle_pooled": "FIDDLE (pooled)", "tarnet_pooled": "TARNet (pooled)",
                  "dragonnet_pooled": "DragonNet (pooled)"}
CAUSALBERT = {"causalbert_target": "CausalBERT (target only)",
              "causalbert_pooled": "CausalBERT (pooled)"}
LEARNING_RATES = ("1e-3", "1e-4")
# The two models used to study variants of TRACE-Agent, and on PeerRead.
STUDY_MODELS = ("deepseek_v4", "qwen3_4b")
# On PeerRead, the effect of the treatment changes by this much in the target.
SHIFTS = {0: "Temporal shift", 1: "Temporal + mechanism shift"}


@dataclass(frozen=True)
class Run:
    """One method with fixed settings, applied to all tasks of a benchmark."""

    output: str                             # output folder, which identifies the run
    method: str
    config: str | None = None               # a file in experiments/configs
    model: str | None = None                # a file in experiments/configs/models
    options: dict[str, Any] = field(default_factory=dict)
    data: str = "tracebench"                # folder of the benchmark

    @property
    def language_model(self) -> str | None:
        """The model the run needs: to answer it, or to provide the hidden states it reads."""
        features = str(self.options.get("features", ""))
        return self.model or next((m for m in MODELS if features.startswith(f"{m}_")), None)

    @property
    def benchmark(self) -> str:
        """What ``python -m experiments data`` must prepare first."""
        if self.model is None and self.language_model is not None:
            return "hidden-states"
        return self.data.split("/")[0]

    def arguments(self, configs: Path, outputs: Path) -> list[str]:
        """The arguments of the ``run`` command that carries it out."""
        args = [self.method]
        if self.config:
            args += ["--config", str(configs / self.config)]
        if self.model:
            args += ["--model-config", str(configs / "models" / f"{self.model}.json")]
        for key, value in self.options.items():
            flag = key.replace("_", "-")
            if isinstance(value, bool):
                args.append(f"--{flag}" if value else f"--no-{flag}")
            elif key in ("learned_from", "reuse_source_from"):  # the output of another run
                args += [f"--{flag}", str(outputs / value)]
            else:
                args += [f"--{flag}", str(value)]
        return [*args, "--output", str(outputs / self.output)]

    def command(self, configs: Path, outputs: Path) -> str:
        """The full command, to be copied into a terminal."""
        return shlex.join(["python", "-m", "experiments", "run", *self.arguments(configs, outputs)])


@dataclass(frozen=True)
class Experiment:
    """A table or figure: the runs it needs, and the function that produces it."""

    name: str
    where: str                              # table or figure of the paper
    title: str
    runs: tuple[Run, ...]
    report: Callable                        # function in analysis/reports.py


def llm(method: str, model: str, suffix: str = "", **options) -> Run:
    """An LLM method with one model on TRACE-Bench."""
    return Run(f"{method}{suffix}/{model}", method, model=model, options=options)


def ml(method: str, group: str = "bow", benchmark: str = "tracebench", **options) -> Run:
    """A statistical method on one benchmark. ``group`` is the output folder."""
    return Run(f"{group}/{method}", method, config=f"{benchmark}/{method}.json",
               options=options, data=benchmark)


def _late_chunk() -> list[Run]:
    """All statistical methods on late-chunk embeddings."""
    runs = []
    for method in ML_METHODS:
        options: dict[str, Any] = {"features": "late_chunk", "groups": "benchmark"}
        if method == "finetune_lasso":      # weaker than on bag-of-words, as in the paper
            options["lasso_alpha"] = 0.001
        runs.append(ml(method, "late_chunk", **options))
    return runs


def _hidden(model: str) -> list[Run]:
    """All statistical methods on the hidden states of one model, for each learning rate."""
    shared, runs = dict(features=f"{model}_prompt_eol_std", groups="benchmark", runs=1), []
    for method in ML_METHODS:
        if method == "finetune_lasso":      # has no learning rate
            runs.append(ml(method, f"hidden/{model}", **shared))
            continue
        for rate in LEARNING_RATES:
            extra = ({"transfer_learning_rate": rate} if method.startswith("l1tcl")
                     else {"restore_best": True})
            runs.append(ml(method, f"hidden/{model}/lr_{rate}", learning_rate=rate,
                           **extra, **shared))
    return runs


def _peerread_llm() -> list[Run]:
    """TRACE-Agent and direct estimation on PeerRead."""
    runs = []
    for shift in SHIFTS:
        for model in STUDY_MODELS:
            options: dict[str, Any] = {"prompt_wording": "peerread"}
            if shift:   # the source is the same, so what was learned from it is used again
                options["reuse_source_from"] = f"peerread/shift_0/trace_agent/{model}"
            # The paper's run of direct estimation with DeepSeek used the base seed 100.
            direct = {"seed": 100} if model == "deepseek_v4" else {}
            for method, extra in (("trace_agent", options), ("direct_reading", direct)):
                runs.append(Run(f"peerread/shift_{shift}/{method}/{model}", method, model=model,
                                options=extra, data=f"peerread/shift_{shift}"))
    return runs


def _peerread_ml() -> list[Run]:
    """All statistical methods on PeerRead."""
    runs = []
    for shift, m_target in ((0, 25), (1, 100)):
        for method in (*ML_METHODS, "fiddle_pooled", *CAUSALBERT):
            group = f"peerread/shift_{shift}"
            name = {"trace_nn": "m_target", "fiddle_target": "m"}.get(method)
            if name:    # the paper's table changes two settings of these methods
                runs.append(ml(method, group, "peerread", shift=shift, clip=0.05,
                               **{name: m_target}))
                group += "_same_settings"
            runs.append(ml(method, group, "peerread", shift=shift))
    return runs


def _simulation() -> list[Run]:
    """All statistical methods, for each dimension and target size of the simulation."""
    runs = []
    for p in (1000, 2500, 5000, 10000):
        for n in range(500, 5001, 500):
            for method in ML_METHODS:
                options: dict[str, Any] = {"p": p, "n_target": n}
                if n == 500 and method in ("trace_nn", "fiddle_target"):
                    options["m_target" if method == "trace_nn" else "m"] = 50
                runs.append(ml(method, f"simulation/p{p}_n{n}", "simulation", **options))
    return runs


# Some of the paper's runs did not send a model's reasoning back to it, or did not repair its
# malformed tool calls. Both are on by default; for each method, these tables give the name of
# the option and the models whose paper runs had it off.
NO_REASONING = {
    "trace_agent": ("source_send_reasoning", ("deepseek_v4", "qwen36_27b", "qwen3_4b")),
    "direct_reading": ("send_reasoning", tuple(m for m in MODELS if m != "gemma4_12b")),
    "plan_execute": ("send_reasoning", ("qwen36_27b", "qwen3_4b")),
}
NO_REPAIR = {
    "trace_agent": ("source_repair_calls", tuple(MODELS)),
    "direct_reading": ("repair_calls", tuple(m for m in MODELS if m != "gemma4_12b")),
    "plan_execute": ("repair_calls", ("qwen36_27b", "qwen3_4b")),
}


def main_llm(method: str, model: str) -> Run:
    """An LLM method on TRACE-Bench, with the settings of the paper's main table."""
    off = [table[method][0] for table in (NO_REASONING, NO_REPAIR)
           if method in table and model in table[method][1]]
    return llm(method, model, **dict.fromkeys(off, False))


def target_only(model: str) -> Run:
    """TRACE-Agent without the source.

    In the paper, all of these runs but the one with Qwen3.6-27B left out up to 64 target rows
    per fold and arm (``reserve_size``); the same is done here.
    """
    reserve = {} if model == "qwen36_27b" else {"reserve_size": 64}
    return llm("trace_agent", model, "_target_only", transfer_arm="target_only", **reserve)


AGENT = tuple(main_llm("trace_agent", m) for m in MODELS)
TARGET_ONLY = tuple(target_only(m) for m in MODELS)
PLAN = tuple(main_llm("plan_execute", m) for m in MODELS)
BOW = tuple(ml(m) for m in ML_METHODS)
STUDY = tuple(run for run in AGENT + TARGET_ONLY if run.model in STUDY_MODELS)
SEARCH = Run("prompt_rounds_search/qwen3_4b", "trace_agent", model="qwen3_4b",
             options=dict(setting="source_only", transfer_arm="target_only", opt_rounds=8,
                          val_size=96))
REPLAY = Run("prompt_rounds/qwen3_4b", "prompt_rounds", model="qwen3_4b",
             options=dict(setting="source_only", learned_from="prompt_rounds_search/qwen3_4b"))

# In the order of the paper.
PAPER = (
    Experiment("main-llm", "Table 1, top", "LLM methods on TRACE-Bench",
               tuple(main_llm(method, m) for m in MODELS for method in LLM_METHODS),
               reports.main_llm),
    Experiment("main-ml", "Table 1, bottom", "Statistical methods on TRACE-Bench",
               BOW, reports.main_ml),
    Experiment("transfer-ablation", "Table 2", "TRACE-Agent against target-only learning",
               AGENT + TARGET_ONLY, reports.transfer_ablation),
    Experiment("prompt-rounds", "Figure 4", "ATE error by context-optimization budget",
               (SEARCH, REPLAY), reports.prompt_rounds),
    Experiment("posterior-shift", "Appendix D.1", "Posterior shift in TRACE-Bench", (),
               reports.posterior_shift),
    Experiment("estimator-choice", "Table 4", "Estimators chosen by Plan-and-execute",
               PLAN, reports.estimator_choice),
    Experiment("late-chunk", "Table 5", "Statistical methods on late-chunk embeddings",
               (*BOW, *_late_chunk()), reports.late_chunk),
    Experiment("hidden-states", "Table 6", "Statistical methods on LLM hidden states",
               (*(run for m in MODELS for run in _hidden(m)), *AGENT), reports.hidden_states),
    Experiment("target-only", "Table 7", "Methods that use target data only",
               (*(ml(m) for m in TARGET_METHODS), ml("causalbert_target", "text"), *TARGET_ONLY),
               reports.target_only),
    Experiment("context-learning", "Table 8", "Always reusing the source, and fixed contexts",
               (*STUDY, *(llm("trace_agent", m, "_base_rate", transfer_arm="base_rate")
                          for m in STUDY_MODELS)), reports.context_learning),
    Experiment("pooled", "Table 9", "Training on source and target together",
               (*(ml(m) for m in POOLED_METHODS), ml("causalbert_pooled", "text"),
                ml("trace_nn"), next(r for r in _late_chunk() if r.method == "trace_nn"),
                llm("trace_agent", "qwen3_4b", "_pooled", transfer_arm="pooled"),
                main_llm("trace_agent", "qwen3_4b")), reports.pooled),
    Experiment("estimators", "Table 10", "AIPW, outcome regression and IPW",
               AGENT + BOW, reports.estimators),
    Experiment("gate-threshold", "Table 11", "TRACE-Agent with other reuse thresholds",
               tuple(run for run in AGENT if run.model in STUDY_MODELS), reports.gate_threshold),
    Experiment("shift-threshold", "Table 12", "TRACE-NN with other covariance thresholds",
               (ml("trace_nn"), Run("bow/trace_nn_delta0", "trace_nn",
                                    config="tracebench/trace_nn.json",
                                    options={"delta": 0.0, "runs": 1})),
               reports.shift_threshold),
    Experiment("peerread-llm", "Table 13", "LLM methods on PeerRead", tuple(_peerread_llm()),
               reports.peerread_llm),
    Experiment("peerread-ml", "Table 14", "Statistical methods on PeerRead",
               tuple(_peerread_ml()), reports.peerread_ml),
    Experiment("simulation", "Figure 5", "Factor-model simulation", tuple(_simulation()),
               reports.simulation),
    Experiment("news", "Table 15", "News device preference",
               tuple(ml(m, "news", "news") for m in ML_METHODS), reports.news),
)

# Not in the paper.
ADDITIONAL = (
    Experiment("intervals", "additional", "Coverage and width of 95% intervals",
               AGENT + BOW, reports.intervals),
    Experiment("unit-effects", "additional", "Error of the effect of single posts (PEHE)",
               AGENT + TARGET_ONLY + BOW, reports.unit_effects),
    Experiment("gate", "additional", "How often TRACE-Agent reuses the source signal",
               AGENT, reports.gate),
    Experiment("noise-floor", "additional", "Error under redraws of the treatment", (),
               reports.noise),
)

EXPERIMENTS = {e.name: e for e in PAPER + ADDITIONAL}
