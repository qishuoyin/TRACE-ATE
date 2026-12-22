"""Direct estimation: the model reads the rows and states an effect.

Its only tool returns rows of the data. It cannot run code, so the number comes from
its own reading.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from trace_ate.agent.chat import TRANSCRIPT_LIMIT
from trace_ate.agent.compaction import run_compacting_chat_loop
from trace_ate.agent.jsonio import extract_tag_payloads, parse_jsonish
from trace_ate.agent.llm import LLM
from trace_ate.agent.method import LLMMethod, TextTask, finite_float
from trace_ate.agent.tools import Sandbox, ToolSpec, looks_like_tool_call, truncate
from trace_ate.core.io import atomic_write_jsonl
from trace_ate.options import option

SYSTEM = """\
You are estimating the average treatment effect (ATE).

Available read-only tool: `read`.
Use it to inspect the provided dataset or datasets.

When finished, reply exactly:
<answer>{"ate": <finite number>}</answer>
Do not write anything after the closing tag."""

USER = """\
The sandbox contains:
{files}

Estimate the average treatment effect (ATE) for the {estimand} dataset."""

NUDGE = (
    "No usable estimate was found in your reply. Do not call any more tools. "
    'Reply exactly: <answer>{"ate": <finite number>}</answer>'
)

MIN_ANSWER_TOKENS = 2048
FINAL_ATE_LINE = re.compile(r"FINAL_ATE:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")


@dataclass
class DirectReadingOptions:
    """Direct estimation."""

    max_tool_calls: int = option(128, "read calls per run")
    context_window: int = option(131072, "the server's --max-model-len")
    max_tokens: int = option(16384, "output budget of one turn")
    send_reasoning: bool = option(True, "send the model's reasoning back with its tool calls")
    repair_calls: bool = option(True, "accept garbled tool names")


def messages(task: TextTask) -> tuple[str, str]:
    """The system and user messages that open the conversation."""
    files = "\n".join(f"- `{name}`: the {Path(name).stem} dataset." for name in task.files)
    return SYSTEM, USER.format(files=files, estimand=task.estimand)


def parse_answer(text: str) -> dict | None:
    """Read the effect from a final reply; None if it states no valid number."""
    if looks_like_tool_call(text):
        return None
    for payload in extract_tag_payloads(text, "answer"):
        obj = parse_jsonish(payload)
        ate = finite_float(obj.get("ate")) if isinstance(obj, dict) else None
        if ate is not None:
            return {"ate": ate, "answer_source": "answer_tag"}
    match = FINAL_ATE_LINE.search(text or "")
    ate = finite_float(match[1]) if match else None
    return None if ate is None else {"ate": ate, "answer_source": "final_ate_line"}


class RowReader:
    """The ``read`` tool. It returns complete rows and records which ones were requested."""

    def __init__(self, frames: dict[str, pd.DataFrame], limit: int):
        self.frames, self.limit = frames, limit
        self.seen: dict[str, set[int]] = {name: set() for name in frames}

    @staticmethod
    def output_limit(context_window: int) -> int:
        """Characters returned per call: at most a quarter of the context window."""
        return max(4_000, min(100_000, int(context_window * 0.25 * 3.5)))

    def coverage(self) -> dict[str, dict]:
        """How many rows of each file the model has seen."""
        return {name: {"n_rows": len(df), "rows_seen": len(self.seen[name]),
                       "fraction_seen": round(len(self.seen[name]) / max(1, len(df)), 4)}
                for name, df in self.frames.items()}

    def read(self, _sandbox: Sandbox, args: dict) -> str:
        """Return ``n`` rows from position ``start``, or as many as fit."""
        def integer(key: str, default: int) -> int:
            try:
                return int(args.get(key, default))
            except (TypeError, ValueError):
                return default

        name = str(args.get("file") or next(iter(self.frames)))
        if name not in self.frames:
            return f"ERROR: unknown file {name!r}; available: {list(self.frames)}"
        df = self.frames[name]
        start, n = max(0, integer("start", 0)), max(1, integer("n", 10))
        if start >= len(df):
            return (f"[read] {name}: start={start} is past the end "
                    f"({len(df)} rows, last index {max(0, len(df) - 1)}).\n")
        end = min(start + n, len(df))
        parts = [f"[read] {name}: rows {start}-{end - 1} requested "
                 f"of {len(df)} total | columns: {', '.join(df.columns)}\n"]
        used, row, cut = len(parts[0]), start, False
        while row < end:
            values = df.iloc[row]
            block = f"--- row {row} ---\n" + "".join(f"{c}: {values[c]}\n" for c in df.columns)
            if used + len(block) + 256 > self.limit:
                if row == start:  # always return one row, however long, so reading can go on
                    keep = max(200, self.limit - used - 256)
                    parts.append(block[:keep] + f"\n...[row {row} truncated, "
                                 f"{len(block) - keep} more chars]\n")
                    self.seen[name].add(row)
                    row, cut = row + 1, True
                break
            parts.append(block)
            used += len(block)
            self.seen[name].add(row)
            row += 1
        where = f"end of {name}" if row >= len(df) else f"continue with start={row}"
        parts.append(f"[{row - start - cut} complete row(s) shown of {end - start} requested"
                     f"{', 1 row truncated to fit' if cut else ''}; {where}]\n")
        text = "".join(parts)
        if len(text) > self.limit:
            notice = f"\n... [truncated to {self.limit:,} total characters]"
            text = text[:self.limit - len(notice)] + notice
        return text

    def tool(self) -> ToolSpec:
        """The tool's description, as sent to the model."""
        return ToolSpec(
            name="read",
            description=(
                "Read a window of COMPLETE rows from a CSV in the sandbox, with "
                "every column of each row. Rows are packed until the output limit, "
                "then the tool reports the `start` index to continue from, so "
                "repeated calls page through the file."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "file": {"type": "string", "enum": list(self.frames),
                             "description": "Which sandbox CSV to read."},
                    "start": {"type": "integer",
                              "description": "First row index to show (0-based)."},
                    "n": {"type": "integer",
                          "description": "How many rows to request; fewer are "
                                         "returned when the output limit is hit."},
                },
                "required": ["file", "start", "n"],
            },
            func=self.read,
        )


class DirectReading(LLMMethod):
    """Runs the conversation and saves the transcript and the rows that were read."""

    name = "direct_reading"
    Options = DirectReadingOptions

    def run(self, task: TextTask, run_dir: Path, seed: int, llm: LLM) -> dict[str, Any]:
        opts = self.options
        reader = RowReader({name: task.frame(name) for name in task.files},
                           RowReader.output_limit(opts.context_window))
        system, user = messages(task)
        sandbox = run_dir / "sandbox"
        sandbox.mkdir()
        try:
            text, transcript = run_compacting_chat_loop(
                llm.client, llm.model, system, user, Sandbox(sandbox),
                tools={"read": reader.tool()}, max_tool_calls=opts.max_tool_calls,
                context_window_tokens=opts.context_window, max_tokens=opts.max_tokens,
                min_answer_tokens=MIN_ANSWER_TOKENS, token_counter=llm.count_tokens,
                done_check=lambda reply: parse_answer(reply) is not None,
                nudge_msg=NUDGE, max_nudges=2, sampling=llm.sampling, seed=seed,
                send_reasoning=opts.send_reasoning, repair_calls=opts.repair_calls)
        finally:
            shutil.rmtree(sandbox, ignore_errors=True)
        # Written before parsing, so a run without an answer can be inspected.
        atomic_write_jsonl(run_dir / "transcript.jsonl",
                           [*transcript, {"final_text": truncate(text, TRANSCRIPT_LIMIT)}],
                           default=str)
        answer = parse_answer(text)
        if answer is None:
            raise ValueError(f"no usable answer; the final reply begins {text[:300]!r}")
        return {**answer, "coverage": reader.coverage(),
                "n_tool_calls": sum("tool" in step for step in transcript),
                "n_compactions": sum("compaction" in step for step in transcript),
                "n_history_shrinks": sum("history_shrunk" in step for step in transcript)}
