"""The reflection agent: studies prediction mistakes and rewrites a context."""

from __future__ import annotations

from concurrent.futures import CancelledError
from pathlib import Path

import pandas as pd

from .chat import TRANSCRIPT_LIMIT, run_chat_loop
from .prompts import MAX_CONTEXT_CHARS, parse_context_block, reflection_messages
from .sampling import SamplingPreset
from .tools import TOOL_OUTPUT_LIMIT, TOOLS, Sandbox, ToolSpec, truncate

# Most rows returned by one call.
MAX_SAMPLE_ROWS = 20
# Most characters shown of one cell.
SAMPLE_CELL_CHARS = 1200

REFLECTION_NUDGE = (
    "No usable context was found in your reply. Output the COMPLETE revised "
    "context now, wrapped exactly in <context>...</context> tags -- non-empty "
    f"and under {MAX_CONTEXT_CHARS} characters. Do not call more tools."
)


def make_sample_rows_tool(view_csv: Path) -> ToolSpec:
    """A tool that returns random rows of the learning data."""
    view_csv = Path(view_csv)

    def _sample_rows(sandbox: Sandbox, args: dict) -> str:
        try:
            n = int(args.get("n", 5))
        except (TypeError, ValueError):
            n = 5
        n = max(1, min(n, MAX_SAMPLE_ROWS))
        try:
            seed = int(args.get("seed", 0))
        except (TypeError, ValueError):
            seed = 0
        if not view_csv.exists():
            return f"ERROR: view file not found: {view_csv.name}"
        df = pd.read_csv(view_csv)
        take = min(n, len(df))
        sample = df.sample(n=take, random_state=seed)
        lines = [
            f"[sample_rows] {take} of {len(df)} rows from {view_csv.name} (seed={seed})",
            "columns: " + ", ".join(str(c) for c in df.columns),
        ]
        for idx, row in sample.iterrows():
            lines.append("")
            lines.append(f"--- row {idx} ---")
            for col in df.columns:
                cell = str(row[col])
                if len(cell) > SAMPLE_CELL_CHARS:
                    cell = (cell[:SAMPLE_CELL_CHARS]
                            + f" ...[truncated, {len(cell) - SAMPLE_CELL_CHARS} more chars]")
                lines.append(f"{col}: {cell}")
        return truncate("\n".join(lines), TOOL_OUTPUT_LIMIT)

    return ToolSpec(
        name="sample_rows",
        description=(
            f"Show a seeded random sample of rows from {view_csv.name} "
            f"(the agent's primary data view), pretty-printed with the "
            f"header; long cells are truncated. Cheap inspection only -- "
            f"use the python tool for whole-dataset computation."
        ),
        parameters={
            "type": "object",
            "properties": {
                "n": {"type": "integer",
                      "description": f"Rows to show (max {MAX_SAMPLE_ROWS}).",
                      "default": 5},
                "seed": {"type": "integer",
                         "description": "Random seed; same seed = same rows.",
                         "default": 0},
            },
            "required": ["n", "seed"],
        },
        func=_sample_rows,
    )


def run_reflection_agent(client, model: str, sampling: SamplingPreset, workdir: Path,
                         current_ctx: str, predictor_description: str,
                         failures: list[dict], *, max_tool_calls: int, max_tokens: int,
                         arm: str, wording: str, seed: int | None = None,
                         cancel=None, send_reasoning: bool = True,
                         repair_calls: bool = True) -> tuple[str | None, list]:
    """Ask for a rewritten context; return it, or None, and the transcript."""
    if cancel is not None and cancel.is_set():
        raise CancelledError("reflection agent cancelled")
    files = sorted(p.name for p in Path(workdir).iterdir() if p.suffix in (".csv", ".json"))
    system, user = reflection_messages(current_ctx, predictor_description, failures,
                                       files, arm=arm, wording=wording)
    tools = dict(TOOLS)
    csvs = [name for name in files if name.endswith(".csv")]
    if csvs:
        tools["sample_rows"] = make_sample_rows_tool(Path(workdir) / csvs[0])
    final_text, transcript = run_chat_loop(
        client, model, system, user, Sandbox(workdir), tools=tools,
        done_check=lambda text: parse_context_block(text) is not None,
        nudge_msg=REFLECTION_NUDGE, max_nudges=2, max_tool_calls=max_tool_calls,
        sampling=sampling, max_tokens=max_tokens, seed=seed, cancel=cancel,
        send_reasoning=send_reasoning, repair_calls=repair_calls)
    transcript = [*transcript, {"final_text": truncate(final_text, TRANSCRIPT_LIMIT)}]
    return parse_context_block(final_text), transcript
