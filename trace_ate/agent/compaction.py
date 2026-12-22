"""Conversations longer than the model's context window.

Direct estimation can read more rows than fit into one prompt.
:func:`run_compacting_chat_loop` keeps such a conversation going: before a request would
exceed the window, the model writes notes, and these replace the earlier messages.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable

from .chat import (
    CONTINUE,
    TRANSCRIPT_LIMIT,
    ChatSession,
    budget_messages,
)
from .tools import Sandbox, truncate

COMPACT_PROMPT = (
    "Your context window is nearly full. Write structured NOTES that preserve "
    "everything needed to finish the task without the conversation above: "
    "(1) per file, exactly which row/line ranges you already read and the next "
    "start index; (2) any running tallies or counts; (3) key observations so "
    "far; (4) your current working answer; (5) what remains to be done. "
    "Reply with ONLY the notes."
)


def approx_prompt_tokens(messages) -> int:
    """Estimate a prompt's length, at three characters per token. This is on the high side."""
    return sum(len(str(m.get("content") or "")) for m in messages) // 3 + 8 * len(messages)


def _render_blob(messages, tool_defs: list[dict]) -> str:
    """The request as one string, to estimate its length and to recognize repeated requests."""
    return json.dumps({"messages": messages, "tools": tool_defs},
                      ensure_ascii=False, default=str, separators=(",", ":"))


def _shrink_history_to_fit(messages: list, *, target_tokens: int,
                           measure: Callable[[list], int],
                           floor_chars: int = 400,
                           max_passes: int = 8) -> dict | None:
    """Shorten old tool results, then old replies, until ``target_tokens`` are left.

    Returns a record for the transcript, or None if nothing was cut.
    """
    before = measure(messages)
    if before <= target_tokens:
        return None
    order = ([i for i, m in enumerate(messages)
              if i >= 2 and m.get("role") == "tool"]
             + [i for i, m in enumerate(messages)
                if i >= 2 and m.get("role") == "assistant"])
    trimmed: set = set()
    dropped_chars = 0
    current = before
    for _ in range(max_passes):
        if current <= target_tokens:
            break
        total_chars = sum(len(str(m.get("content") or "")) for m in messages)
        # Characters per token, measured on this conversation, since it varies a lot
        # between stories and tool descriptions.
        per_token = max(1.0, total_chars / max(1, current))
        need_chars = int((current - target_tokens) * per_token * 1.15) + 1
        cut_this_pass = 0
        for idx in order:
            if need_chars <= 0:
                break
            content = str(messages[idx].get("content") or "")
            room = len(content) - floor_chars
            if room <= 0:
                continue
            cut = min(need_chars, room)
            note = f"\n...[{cut:,} chars dropped: context window]"
            if cut <= len(note):
                # The note about the cut would be longer than the cut itself.
                continue
            # Replace the message instead of changing it: the caller may keep a copy of
            # the list that shares its messages.
            messages[idx] = {**messages[idx],
                             "content": content[:len(content) - cut] + note}
            dropped_chars += cut
            need_chars -= cut
            cut_this_pass += cut
            trimmed.add(idx)
        if not cut_this_pass:
            break
        measured = measure(messages)
        if measured >= current:
            # Cutting no longer makes the request shorter.
            break
        current = measured
    if not trimmed:
        return None
    return {"history_shrunk": {"tokens_before": before, "tokens_after": current,
                               "messages_trimmed": len(trimmed),
                               "chars_dropped": dropped_chars}}


class _TokenMeter:
    """Measures a request in tokens, with the server's own count if it provides one."""

    def __init__(self, schema: list[dict], counter):
        self.schema, self.counter = schema, counter
        self._key, self._value = None, 0

    def __call__(self, messages: list) -> int:
        blob = _render_blob(messages, self.schema)
        key = hashlib.blake2b(blob.encode("utf-8"), digest_size=16).digest()
        if key != self._key:
            counted = self.counter(messages, self.schema) if self.counter else None
            self._key = key
            self._value = int(counted) if counted is not None else len(blob) // 3 + 16
        return self._value


def run_compacting_chat_loop(client, model: str, system: str, user: str, sandbox: Sandbox, *,
                             max_tool_calls: int, context_window_tokens: int,
                             max_tokens: int = 16384, min_answer_tokens: int = 2048,
                             shrink_floor_chars: int = 400, notes_char_limit: int = 12000,
                             token_counter: Callable[[list, list], int | None] | None = None,
                             done_check: Callable[[str], bool] | None = None,
                             nudge_msg: str | None = None, max_nudges: int = 3,
                             **session_options) -> tuple[str, list]:
    """Like :func:`~trace_ate.agent.chat.run_chat_loop`, for conversations of any length.

    If the next request would not fit into the window, the model first writes notes that
    replace the history. If that is not enough, old tool results are cut.

    Args:
        context_window_tokens: the window of the served model.
        max_tokens: longest reply.
        min_answer_tokens: room that is always kept for the reply.
        shrink_floor_chars: messages are never cut below this length.
        notes_char_limit: longest notes.
        token_counter: exact token count of a request, if the server provides one.
    """
    if min(context_window_tokens, min_answer_tokens, shrink_floor_chars) <= 0:
        raise ValueError("window, answer reserve and shrink floor must be positive")
    if max_tokens < min_answer_tokens:
        raise ValueError("max_tokens must be at least min_answer_tokens")

    session = ChatSession(client, model, sandbox, **session_options)
    size = _TokenMeter(session.schema, token_counter)
    opening = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    messages = list(opening)
    nudges, compactions, final_turn = 0, 0, False
    # Notes did not shorten a history of this length, so do not try again below it.
    summarize_floor: int | None = None
    protect_latest_tail = False

    def take_notes(history: list, *, mode: str, before: int) -> list | None:
        """A new history that consists of the model's notes, or None if it wrote none."""
        session.check_cancelled()
        request = [*history, {"role": "user", "content": COMPACT_PROMPT}]
        budget = min(max_tokens, context_window_tokens - size(request))
        if budget < min_answer_tokens:
            return None
        reply = session.send(request, max_tokens=int(budget), allow_tools=False)
        notes = truncate(reply.content, notes_char_limit)
        session.transcript.append({
            "compaction": compactions, "mode": mode, "prompt_tokens_before": before,
            "notes": truncate(notes, TRANSCRIPT_LIMIT)})
        if not notes.strip():
            return None
        return [*opening,
                {"role": "assistant",
                 "content": "NOTES SO FAR (context was compacted):\n" + notes},
                {"role": "user", "content": "Continue the task from your notes."}]

    def shrink(target: int) -> bool:
        """Cut old messages; return whether the conversation now fits ``target``."""
        record = _shrink_history_to_fit(messages, target_tokens=target, measure=size,
                                        floor_chars=shrink_floor_chars)
        if record is not None:
            session.transcript.append(record)
        return size(messages) <= target

    def may_summarize(tokens: int) -> bool:
        """False if notes have already failed to help at this length."""
        return summarize_floor is None or tokens > summarize_floor

    while True:
        # Make room for the next request.
        tokens = size(messages)
        if tokens + max_tokens > context_window_tokens:
            if tokens + min_answer_tokens > context_window_tokens:
                shrink(context_window_tokens - max_tokens)
                tokens = size(messages)
            if (tokens + max_tokens > context_window_tokens and not final_turn
                    and may_summarize(tokens) and not protect_latest_tail):
                rebuilt = take_notes(messages, mode="full", before=tokens)
                if rebuilt is not None and size(rebuilt) < tokens:
                    messages = rebuilt
                    compactions += 1
                else:
                    summarize_floor = tokens
                continue
            if tokens + min_answer_tokens > context_window_tokens:
                if not shrink(context_window_tokens - min_answer_tokens):
                    raise RuntimeError(
                        f"context is {size(messages):,} rendered tokens with nothing left "
                        f"to trim, against a {context_window_tokens:,}-token window")
                tokens = size(messages)

        # One turn, as in run_chat_loop.
        message = session.send(messages, allow_tools=not final_turn,
                               max_tokens=min(max_tokens, context_window_tokens - tokens))
        protect_latest_tail = False
        text = message.content or ""
        calls = [] if final_turn else session.tool_calls(message)
        history = list(messages)
        messages.append(session.reply(message, calls))
        if not calls:
            if done_check is None or done_check(text) or nudges >= max_nudges:
                return text, session.transcript
            nudges += 1
            messages.append({"role": "user", "content": nudge_msg or CONTINUE})
            continue
        if session.n_tool_calls >= max_tool_calls:
            messages.extend(budget_messages(calls))
            final_turn = True
            continue
        messages.extend(session.run_tools(calls))

        # The results just received do not fit. Summarize only what came before them, so
        # that the model still sees what it asked for.
        tokens = size(messages)
        if tokens + max_tokens > context_window_tokens:
            tail = messages[len(history):]
            if may_summarize(tokens):
                rebuilt = take_notes(history, mode="before_latest", before=tokens)
                if rebuilt is not None and size([*rebuilt, *tail]) < tokens:
                    history = rebuilt
                    compactions += 1
                else:
                    summarize_floor = tokens
            messages = [*history, *tail]
            protect_latest_tail = True
            if size(messages) + max_tokens > context_window_tokens:
                shrink(context_window_tokens - max_tokens)
