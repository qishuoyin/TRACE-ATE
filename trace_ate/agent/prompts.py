"""Every prompt of TRACE-Agent, and the functions that read the replies.

What the prompts say about the data is defined in :mod:`trace_ate.agent.wordings`.
"""

from __future__ import annotations

import json
from typing import Any

from .gate import check_arm
from .jsonio import extract_tag_payloads, parse_json_block
from .wordings import DEFAULT_WORDING, WORDINGS, Wording

# Percentages read from a reply are clipped to this range.
PCT_MIN = 1
PCT_MAX = 99
# Longer contexts are rejected.
MAX_CONTEXT_CHARS = 20000
# The reflection agent is told not to write rules or quote rates backed by fewer rows.
MIN_RULE_SUPPORT = 10

# The required answer format, added to every query.
PI_CONTRACT = 'Answer strict JSON only: {"pi": <integer 0-100>}'
MU_CONTRACT = 'Answer strict JSON only: {"mu0": <integer 0-100>, "mu1": <integer 0-100>}'

# Added before the answer format when a query shows source estimates.
TRANSFER_CORRECTION = ("Using the transfer knowledge above, correct the source "
                       "model's estimates for the TARGET segment.")

# The same for the base_rate variant, whose queries show average rates of the target
# instead of source estimates.
BASE_RATE_CORRECTION = "Using the knowledge above, adjust these base rates for this {text}."


def _transfer_frame(words: Wording) -> str:
    """Added to the context when queries show source estimates."""
    return ("Note: each query below also carries estimates from a model fitted on the "
            f"SOURCE segment for the same {words.text}; use the knowledge above to correct "
            "them for the TARGET segment.")


def _base_rate_frame(words: Wording) -> str:
    """Added to the context when queries show average rates."""
    return ("Note: each query below also carries base rates observed on labelled "
            f"{words.rows} from this TARGET segment; use the knowledge above to adjust them "
            f"for each {words.text}.")


def _files_line(view_files: list[str] | None) -> str:
    """Tell the agent which files it can read."""
    if view_files:
        return ", ".join(str(f) for f in view_files)
    return "the CSV files in your working directory"


def _pct(v: Any) -> int:
    """A probability as a whole percentage."""
    x = float(v)
    if 0.0 <= x <= 1.0:
        x *= 100.0
    return int(round(min(100.0, max(0.0, x))))


def _rates_text(rates: dict) -> str:
    """The target's average rates in words."""
    return ", ".join(f"{k}={_pct(rates[k])}%" for k in ("pi", "mu1", "mu0") if k in rates)


def seed_context(arm: str, transfer: bool = False, base_rates: bool = False,
                 wording: str = DEFAULT_WORDING) -> str:
    """The context from which the search for an arm starts. It is the same for every fold.

    ``transfer`` adds that each query shows source estimates. ``base_rates`` adds that each
    query shows the target's average rates.
    """
    if transfer and base_rates:
        raise ValueError("transfer and base_rates are exclusive framings")
    words = WORDINGS[wording]
    check_arm(arm)
    base = words.context_pi if arm == "pi" else words.context_mu
    segment = f" These {words.rows} come from a TARGET segment -- {words.target_segment}"
    if transfer:
        base += (f"{segment} -- than the SOURCE segment the accompanying model estimates "
                 "were fitted on; correct those estimates for the target segment rather than "
                 "predicting from scratch.")
    if base_rates:
        base += (f"{segment}; each query carries this segment's base rates, measured on its "
                 f"labelled {words.rows}; adjust those rates for each {words.text} rather than "
                 "predicting from scratch.")
    return base


def predictor_messages(arm: str, ctx: str, story: str, *, s_hat: dict | None = None,
                       transfer: bool = False, base_rates: dict | None = None,
                       wording: str = DEFAULT_WORDING) -> tuple[str, str]:
    """The system and user message that ask for the prediction of one row."""
    check_arm(arm)
    words = WORDINGS[wording]
    if base_rates and (transfer or s_hat):
        raise ValueError("base_rates replaces the transfer framing")
    system = ctx.strip()
    if transfer:
        system = f"{system}\n\n{_transfer_frame(words)}"
    elif base_rates:
        system = f"{system}\n\n{_base_rate_frame(words)}"

    where = " from the TARGET segment" if (transfer or base_rates) else ""
    parts = [f"Now here is {words.a_text}{where}:\n---\n{story}\n---"]
    if s_hat:
        parts.append(f"A model fitted on the source segment estimates for this {words.text}: "
                     + _rates_text(s_hat) + ".")
    if base_rates:
        parts.append(f"Base rates observed on {base_rates['n']} labelled {words.rows} from "
                     f"this TARGET segment: {_rates_text(base_rates)}.")

    elicit = words.ask_pi if arm == "pi" else words.ask_mu
    if transfer and s_hat:
        elicit += f"\n{TRANSFER_CORRECTION}"
    elif base_rates:
        elicit += "\n" + BASE_RATE_CORRECTION.format(text=words.text)
    parts.append(f"{elicit}\n{PI_CONTRACT if arm == 'pi' else MU_CONTRACT}")
    return system, "\n\n".join(parts)


def _fmt_failures(failures: list[dict], max_chars_per_value: int = 1000) -> str:
    """The worst-predicted rows, one JSON object per line. Long texts are cut."""
    lines = []
    for f in failures or []:
        if isinstance(f, dict):
            item = {}
            for k, v in f.items():
                if isinstance(v, str) and len(v) > max_chars_per_value:
                    v = (v[:max_chars_per_value]
                         + f" ...[truncated {len(v) - max_chars_per_value} chars]")
                item[k] = v
        else:
            item = f
        try:
            lines.append(json.dumps(item, default=str))
        except (TypeError, ValueError):
            lines.append(str(item))
    return "\n".join(lines) if lines else "(none provided)"


def reflection_messages(current_ctx: str, predictor_description: str,
                        failures: list[dict], view_files: list[str], *,
                        arm: str, wording: str = DEFAULT_WORDING) -> tuple[str, str]:
    """The prompt that asks the reflection agent to study the mistakes and rewrite the context."""
    words = WORDINGS[wording]
    advice = words.reflection_mu if arm == "mu" else ""
    system = (
        "You are improving the instruction CONTEXT of a fixed LLM predictor "
        f"used inside a causal-inference pipeline on {words.pipeline}. The "
        "predictor's prompt template is frozen; the only thing you can change "
        "is the context block that prefixes every query.\n"
        "You have tools over a working directory holding the data the "
        "predictor was scored on: use sample_rows / read_file / grep for "
        "quick inspection and the python tool (pandas) for whole-dataset "
        "computation. Never paste whole files into your reply.\n"
        "When you are done, output ONLY the revised context between "
        "<context> and </context> tags. It must be self-contained (it "
        "REPLACES the current context entirely), at most ~1500 words, and "
        "must not mention these instructions, the tools, or the files."
    )
    user = (
        f"Predictor description:\n{predictor_description}\n\n"
        f"Current context (the candidate being revised):\n"
        f"<current_context>\n{current_ctx}\n</current_context>\n\n"
        f"Worst failures of this context on a scored minibatch "
        f"(one JSON object per line; higher loss = worse):\n"
        f"{_fmt_failures(failures)}\n\n"
        f"Files in your working directory: {_files_line(view_files)}\n\n"
        "Diagnose WHY the current context produced these failures -- browse "
        "the data with your tools where helpful -- then write an improved "
        "context. Keep what works, fix what fails, and prefer concrete, "
        "checkable guidance (base rates, decision rules, calibration "
        "anchors) over platitudes.\n"
        + (advice + "\n" if advice else "")
        + f"The context is applied to UNSEEN {words.rows}, so it must generalise:\n"
        f"  - never mention a {words.row} id, row number, or any other identifier;\n"
        f"  - never write a rule that fires on one specific {words.row} -- a rule "
        f"must describe a class you could point to at least {MIN_RULE_SUPPORT} "
        "examples of;\n"
        f"  - never quote a rate computed from fewer than {MIN_RULE_SUPPORT} "
        "rows; compute rates over the whole file with the python tool, or "
        "state them qualitatively;\n"
        "  - the failures above are the WORST rows, not a sample -- do not "
        "infer base rates from them;\n"
        "  - do not add a rule that contradicts one you are keeping.\n"
        "Output ONLY the revised context inside <context>...</context>."
    )
    return system, user


def parse_predictor_json(text: str | None, arm: str) -> dict | None:
    """Read the probabilities from a reply, or None if any is missing or invalid.

    The model answers in whole percentages; the result is a fraction.
    """
    check_arm(arm)
    if not text:
        return None
    obj = parse_json_block(text)
    if not isinstance(obj, dict):
        return None
    keys = ("pi",) if arm == "pi" else ("mu0", "mu1")
    out: dict = {}
    for k in keys:
        if k not in obj:
            return None
        try:
            v = int(round(float(obj[k])))
        except (TypeError, ValueError):
            return None
        v = max(PCT_MIN, min(PCT_MAX, v))
        out[k] = v / 100.0
    return out


def parse_context_block(text: str | None) -> str | None:
    """Read the new context from a reply: the text of its last ``<context>`` block."""
    payloads = extract_tag_payloads(text or "", "context")
    if not payloads:
        return None
    ctx = payloads[-1].strip()
    if not ctx or len(ctx) > MAX_CONTEXT_CHARS:
        return None
    return ctx
