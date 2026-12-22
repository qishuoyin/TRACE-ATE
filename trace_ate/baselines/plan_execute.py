"""Plan-and-execute: one agent writes an analysis plan, another carries it out.

Both can read files and run Python. The second chooses a causal estimator, runs it and
writes its answer to ``result.json``.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trace_ate.agent.chat import TRANSCRIPT_LIMIT, run_chat_loop
from trace_ate.agent.llm import LLM, ServerOptions
from trace_ate.agent.method import LLMMethod, TextTask, finite_float
from trace_ate.agent.tools import Sandbox, looks_like_tool_call, truncate
from trace_ate.core.io import atomic_write_json, atomic_write_text
from trace_ate.options import option

from .direct_reading import FINAL_ATE_LINE

_ROW = {"reddit": 'Each row of the data is a Reddit "Am I The Asshole" (AITA) post:',
        "neutral": "Each row represents one post from a semi-synthetic moral judgment dataset:"}

ATE_DEFINITION = """\
Estimand: the Average Treatment Effect (ATE) on the TARGET population.
{row}
  - `story`   : the full raw post text. This is the ONLY covariate.
  - `T`       : binary treatment in {{0, 1}}.
  - `Y`       : observed binary outcome in {{0, 1}}.
  - `post_id` : an opaque id (not a covariate).
ATE = E[Y(1) - Y(0)] over the target population.

The data is OBSERVATIONAL: treatment assignment T may depend on the post
content, so the naive difference of means E[Y|T=1] - E[Y|T=0] is confounded and
biased. You must account for the confounding induced by the post content
(`story`). Only the observed (T, Y) and the text are available -- there are no
counterfactual outcomes or true assignment probabilities."""

SETTING_TRANSFER = """\
Two files are present in the sandbox:
  - `source.csv` : a larger, related but DISTRIBUTION-SHIFTED population.
  - `target.csv` : the population whose ATE you must estimate.
You MAY use `source.csv` to improve estimation via transfer learning, but the
estimand is the TARGET ATE computed on `target.csv`."""

SETTING_TARGET_ONLY = """\
One file is present in the sandbox:
  - `target.csv` : the population whose ATE you must estimate.
Estimate the ATE on this target population."""

RESULT_CONTRACT = """\
When finished, you MUST write a file `result.json` into the sandbox directory
containing a JSON object:
    {"ate": <float>, "method": "<short description>", "notes": "<optional>"}
and also print a final line exactly of the form:
    FINAL_ATE: <value>
where <value> is the numeric target-ATE estimate."""

EXECUTION_REQUIREMENTS = """\
Implementation requirements for the final computation:
  - Use the `python` tool for all computation. Put valid multi-line Python code
    directly in the tool's `code` field.
  - Do not use shell commands, heredocs, `python -c`, or command-string quoting.
  - Keep the final computation in one self-contained `python` tool call.
  - Before printing FINAL_ATE, verify the ATE is finite, write result.json with
    json.dump(..., allow_nan=False), then read it back with json.load."""

PLAN_NUDGE = (
    "You have not yet produced the plan. Output the COMPLETE step-by-step plan now "
    "as your final assistant message. Do not call more tools unless strictly necessary."
)
EXECUTE_NUDGE = (
    "No usable result was found: result.json is missing or has no finite numeric 'ate'. "
    "Use the python tool with self-contained multi-line code to compute the estimate, "
    "write result.json with json.dump(..., allow_nan=False), read it back to validate "
    "it, and print a final line 'FINAL_ATE: <value>'. Continue now."
)


@dataclass
class PlanExecuteOptions:
    """Plan-and-execute."""

    max_tool_calls: int = option(100, "tool calls per agent")
    max_tokens: int = option(81920, "output budget of one turn")
    max_nudges: int = option(3, "reminders sent to an agent that stops without a result")
    python_timeout: int = option(900, "seconds per python call")
    python_threads: int = option(2, "BLAS threads per python call")
    send_reasoning: bool = option(True, "send the model's reasoning back with its tool calls")
    repair_calls: bool = option(True, "accept garbled tool names, and explain "
                                      "errors in the arguments")
    prompt_wording: str = option("reddit", "how prompts name the corpus",
                                 choices=tuple(_ROW))
    planner_model: str | None = option(None, "served name of a separate planner "
                                             "(default: the executor also plans)")
    planner_profile: str | None = option(None, "decoding presets of the separate planner")
    planner_base_url: str | None = option(None, "endpoint of the separate planner",
                                          scheduling=True)


def planner_messages(files: list[str], wording: str) -> tuple[str, str]:
    """The prompt that asks for a plan."""
    setting = SETTING_TRANSFER if "source.csv" in files else SETTING_TARGET_ONLY
    system = (
        "You are an expert causal-inference statistician acting as the PLANNER.\n\n"
        f"{ATE_DEFINITION.format(row=_ROW[wording])}\n\n{setting}\n\n"
        "You have tools (read_file, grep, python) operating inside a sandbox directory "
        "that holds the dataset CSV file(s). Use them to inspect the data BEFORE "
        "planning.\n\n"
        "Your job is ONLY to produce a concrete, step-by-step PLAN that a separate, less "
        "capable EXECUTOR model will follow to estimate the target ATE. The plan must:\n"
        "  - name exactly which file(s) and columns to use;\n"
        "  - give a concrete, step-by-step procedure for estimating the target ATE that "
        "correctly accounts for the confounding described above;\n"
        "  - be explicit and self-contained enough for a less capable executor to follow;\n"
        f"  - finish by instructing the executor to satisfy this contract:\n{RESULT_CONTRACT}\n\n"
        f"Also require these implementation safeguards:\n{EXECUTION_REQUIREMENTS}\n\n"
        "Do NOT compute the ATE yourself. Inspect, then output the plan as your final message."
    )
    return system, (f"The sandbox directory contains these files: {files}.\n"
                    "Inspect the data with your tools, then write the executor's plan.")


def executor_messages(plan: str, files: list[str]) -> tuple[str, str]:
    """The prompt that hands over the plan."""
    system = (
        "You are the executor of the ATE estimation tasks for the target dataset.\n"
        f"Here is the plan: {plan}\n\n"
        f"You operate inside a sandbox directory containing: {files}. Use the tools "
        "(read_file, grep, python) to carry out the plan. Follow the plan faithfully.\n\n"
        f"{RESULT_CONTRACT}\n\n{EXECUTION_REQUIREMENTS}"
    )
    return system, "Begin executing the plan now and report the final ATE."


def plan_is_done(text: str) -> bool:
    """Whether a reply contains a finished plan, not another tool call."""
    return len((text or "").strip()) >= 40 and not looks_like_tool_call(text)


def read_result(sandbox: Path, final_text: str) -> dict | None:
    """The agent's answer: from ``result.json`` if it is valid, else from its last message."""
    candidates = []
    try:
        candidates.append(("result_json", json.loads((sandbox / "result.json").read_text())))
    except (OSError, ValueError):
        pass
    if not looks_like_tool_call(final_text):
        decoder = json.JSONDecoder()
        for brace in re.finditer(r"\{", final_text or ""):
            try:
                obj, _ = decoder.raw_decode(final_text[brace.start():])
            except ValueError:
                continue
            candidates.append(("final_message", obj))
        match = FINAL_ATE_LINE.search(final_text or "")
        if match:
            candidates.append(("final_ate_line", {"ate": match[1]}))
    for origin, obj in candidates:
        ate = finite_float(obj.get("ate")) if isinstance(obj, dict) else None
        if ate is not None:
            return {"ate": ate, "method": str(obj.get("method") or ""),
                    "notes": str(obj.get("notes") or ""), "answer_source": origin}
    return None


class PlanExecute(LLMMethod):
    """Runs the planner and the executor in a temporary copy of the task's files."""

    name = "plan_execute"
    Options = PlanExecuteOptions

    def __init__(self, llm: LLM, options: PlanExecuteOptions):
        super().__init__(llm, options)
        self.planner = None
        if options.planner_model:
            if not (options.planner_profile and options.planner_base_url):
                raise ValueError("a separate planner needs planner_profile and planner_base_url")
            self.planner = LLM.connect(ServerOptions(
                model=options.planner_model, profile=options.planner_profile,
                base_url=options.planner_base_url))

    def _agent(self, llm: LLM, prompts: tuple[str, str], sandbox: Path, **loop) -> tuple[str, list]:
        """Run one of the two agents to completion. Its requests carry no seed."""
        opts = self.options
        box = Sandbox(sandbox, python_timeout=opts.python_timeout,
                      python_threads=opts.python_threads, read_limit=None)
        return run_chat_loop(
            llm.client, llm.model, *prompts, box, max_tool_calls=opts.max_tool_calls,
            max_tokens=opts.max_tokens, max_nudges=opts.max_nudges, nudge_final=False,
            sampling=llm.sampling, strict_arguments=True, send_reasoning=opts.send_reasoning,
            repair_calls=opts.repair_calls, **loop)

    def run(self, task: TextTask, run_dir: Path, seed: int, llm: LLM) -> dict[str, Any]:
        if task.estimand != "target":
            raise ValueError("plan_execute is defined for a target population")
        sandbox = run_dir / "sandbox"
        sandbox.mkdir()
        for name in task.files:
            shutil.copy2(task.directory / name, sandbox / name)
        record: dict[str, Any] = {}
        try:
            plan, record["planner"] = self._agent(
                self.planner or llm, planner_messages(task.files, self.options.prompt_wording),
                sandbox, done_check=plan_is_done, nudge_msg=PLAN_NUDGE)
            atomic_write_text(run_dir / "plan.md", plan + "\n")
            text, record["executor"] = self._agent(
                llm, executor_messages(plan, task.files), sandbox,
                done_check=lambda reply: read_result(sandbox, reply) is not None,
                nudge_msg=EXECUTE_NUDGE)
            record["final_text"] = truncate(text, TRANSCRIPT_LIMIT)
            answer = read_result(sandbox, text)
        finally:
            atomic_write_json(run_dir / "transcript.json", record, default=str)
            for name in task.files:
                (sandbox / name).unlink(missing_ok=True)
        if answer is None:
            raise ValueError(f"no usable answer; the final reply begins {text[:300]!r}")
        return {**answer, "n_tool_calls": len(record["planner"]) + len(record["executor"])}
