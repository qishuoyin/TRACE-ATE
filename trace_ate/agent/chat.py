"""The conversation between an agent and its tools."""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import CancelledError
from typing import Any

from .backends import AgentCompletionTimeout
from .sampling import DEFAULT_SAMPLING, SamplingPreset
from .tools import (
    TOOLS,
    Sandbox,
    ToolSpec,
    arguments_as_json,
    chat_schema,
    execute_tool,
    parse_arguments,
    parse_arguments_strict,
    parse_tool_calls,
    truncate,
)

log = logging.getLogger(__name__)

TRANSCRIPT_LIMIT = 4000         # characters of a tool result kept in the transcript
CONTINUE = "Please continue."
BUDGET_NUDGE = (
    "Tool-call budget reached: do not call any more tools. Produce your final answer now "
    "based on what you have already computed."
)


class ChatSession:
    """One conversation: sends messages, runs tool calls and records what happened.

    ``strict_arguments`` tells the model what to correct when the arguments of a call cannot be
    read, instead of running the call without arguments. ``send_reasoning`` repeats the model's
    reasoning to it together with its tool calls, which some models need to continue their
    thoughts. ``repair_calls`` accepts garbled tool names; without it, ``strict_arguments`` has no
    effect either.
    """

    def __init__(self, client, model: str, sandbox: Sandbox, *,
                 tools: dict[str, ToolSpec] | None = None,
                 sampling: SamplingPreset = DEFAULT_SAMPLING, seed: int | None = None,
                 cancel=None, max_turn_stalls: int = 2, strict_arguments: bool = False,
                 send_reasoning: bool = True, repair_calls: bool = True):
        self.client, self.model, self.sandbox = client, model, sandbox
        self.tools = TOOLS if tools is None else tools
        self.schema = chat_schema(self.tools)
        self.sampling, self.seed, self.cancel = sampling, seed, cancel
        self.max_turn_stalls, self.send_reasoning = max_turn_stalls, send_reasoning
        self.repair_calls = repair_calls
        self.strict_arguments = strict_arguments and repair_calls
        self.turn = self.stalls = self.n_tool_calls = 0
        self.transcript: list[dict] = []

    def check_cancelled(self) -> None:
        """Stop if the run has been cancelled."""
        if self.cancel is not None and self.cancel.is_set():
            raise CancelledError("agent chat loop cancelled")

    def send(self, messages: list, *, max_tokens: int, allow_tools: bool) -> Any:
        """Ask for the next reply. If the server times out, the same request is sent again."""
        request = dict(model=self.model, messages=messages, tools=self.schema,
                       tool_choice="auto" if allow_tools else "none",
                       max_tokens=max_tokens, **self.sampling.as_create_kwargs())
        if self.seed is not None:
            request["seed"] = (int(self.seed) ^ self.turn) & 0x7FFFFFFF
        while True:
            self.check_cancelled()
            try:
                response = self.client.chat.completions.create(**request)
            except (AgentCompletionTimeout, TimeoutError) as exc:
                self.stalls += 1
                if self.stalls > self.max_turn_stalls:
                    raise
                log.warning("turn %d stalled (%r); retry %d/%d", self.turn, exc,
                            self.stalls, self.max_turn_stalls)
                continue
            self.turn += 1
            return response.choices[0].message

    def tool_calls(self, message) -> list[dict]:
        """The tool calls contained in a reply."""
        return parse_tool_calls(message.tool_calls, message.content, self.tools,
                                repair_names=self.repair_calls)

    def reply(self, message, calls: list[dict]) -> dict:
        """The model's reply in the form in which it is added to the conversation."""
        return assistant_message(message, calls, with_reasoning=self.send_reasoning)

    def run_tools(self, calls: list[dict]) -> list[dict]:
        """Run the calls and return the messages that carry their results."""
        messages = []
        for call in calls:
            try:
                args = (parse_arguments_strict(call["arguments"], self.tools.get(call["name"]))
                        if self.strict_arguments else parse_arguments(call["arguments"]))
                result = execute_tool(call["name"], args, self.sandbox, self.tools,
                                      explain_missing=self.strict_arguments)
            except ValueError as exc:
                args = {"__raw_arguments__": truncate(str(call["arguments"]), 2000)}
                result = f"ERROR: tool {call['name']}: {exc}"
            self.check_cancelled()
            step = {"tool": call["name"], "args": args,
                    "result": truncate(result, TRANSCRIPT_LIMIT)}
            if call["source"] == "text":
                step["source"] = "text_tool_call"
            self.transcript.append(step)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            self.n_tool_calls += 1
        return messages


def assistant_message(message, calls: list[dict], *, with_reasoning: bool = True) -> dict:
    """The model's reply in the form in which it is added to the conversation."""
    if not calls:
        return {"role": "assistant", "content": message.content or ""}
    echo = {"role": "assistant", "content": "", "tool_calls": [
        {"id": c["id"], "type": "function",
         "function": {"name": c["name"], "arguments": arguments_as_json(c["arguments"])}}
        for c in calls]}
    reasoning = (getattr(message, "reasoning", None)
                 or getattr(message, "reasoning_content", None))
    if reasoning and with_reasoning:
        echo["reasoning"] = reasoning
    return echo


def budget_messages(calls: list[dict]) -> list[dict]:
    """Ask for the final answer because the tool budget is used up.

    Open tool calls receive the same text as their result, since the API requires one.
    """
    return [*({"role": "tool", "tool_call_id": c["id"], "content": BUDGET_NUDGE}
              for c in calls), {"role": "user", "content": BUDGET_NUDGE}]


def run_chat_loop(client, model: str, system: str, user: str, sandbox: Sandbox, *,
                  max_tool_calls: int, max_tokens: int = 81920,
                  done_check: Callable[[str], bool] | None = None,
                  nudge_msg: str | None = None, max_nudges: int = 3,
                  nudge_final: bool = True, **session_options) -> tuple[str, list]:
    """Hold a conversation until the agent is done; return its last reply and the transcript.

    Args:
        client, model: where and to which model the messages are sent.
        system, user: the opening messages.
        sandbox: the folder on which the tools act.
        max_tool_calls: after this many calls, the agent must answer without tools.
        done_check: accepts or rejects a reply without tool calls as final.
        nudge_msg, max_nudges: what to say, and how often, after a rejected reply.
        nudge_final: whether to keep asking once the tool budget is used up.
    """
    session = ChatSession(client, model, sandbox, **session_options)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    nudges, final_turn = 0, False
    while True:
        message = session.send(messages, max_tokens=max_tokens, allow_tools=not final_turn)
        text = message.content or ""
        calls = [] if final_turn else session.tool_calls(message)
        messages.append(session.reply(message, calls))
        if calls:
            if session.n_tool_calls >= max_tool_calls:
                messages.extend(budget_messages(calls))
                final_turn = True
            else:
                messages.extend(session.run_tools(calls))
            continue
        if (done_check is None or done_check(text) or nudges >= max_nudges
                or (final_turn and not nudge_final)):
            return text, session.transcript
        nudges += 1
        messages.append({"role": "user", "content": nudge_msg or CONTINUE})
