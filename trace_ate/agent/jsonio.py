"""Find and read JSON in the free text of a model's reply."""

from __future__ import annotations

import ast
import json
import re
from typing import Any


def extract_tag_payloads(text: str, tag: str) -> list[str]:
    """The contents of every ``<tag>...</tag>`` in ``text``."""
    text = text or ""
    pattern = rf"<{tag}>\s*(.*?)\s*</{tag}>"
    payloads = [m.group(1).strip() for m in re.finditer(pattern, text, re.DOTALL | re.I)]
    if payloads:
        return payloads
    stripped = text.lstrip()
    opener = f"<{tag}>"
    if stripped.lower().startswith(opener.lower()):
        return [stripped[len(opener):].strip()]
    return []


def parse_jsonish(payload: str) -> Any | None:
    """Read JSON that may be fenced, followed by other text, or written as a Python literal."""
    payload = payload.strip()
    if payload.startswith("```"):
        payload = re.sub(r"^```(?:json)?\s*", "", payload, flags=re.I)
        payload = re.sub(r"\s*```$", "", payload)
    try:
        return json.loads(payload)
    except ValueError:
        pass
    try:
        return json.JSONDecoder().raw_decode(payload)[0]
    except ValueError:
        pass
    try:
        return ast.literal_eval(payload)
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        return None


def _balanced_spans(text: str):
    """Every part of the text with matching braces or brackets, in order."""
    openers = "{["
    closers = "}]"
    for i, ch in enumerate(text):
        if ch not in openers:
            continue
        depth = 0
        in_str: str | None = None
        escape = False
        for j in range(i, len(text)):
            c = text[j]
            if in_str is not None:
                if escape:
                    escape = False
                elif c == "\\":
                    escape = True
                elif c == in_str:
                    in_str = None
            elif c in "\"'":
                in_str = c
            elif c in openers:
                depth += 1
            elif c in closers:
                depth -= 1
                if depth == 0:
                    yield text[i:j + 1]
                    break


def parse_json_block(text: str) -> Any | None:
    """The first JSON value found in a reply, or None."""
    text = (text or "").strip()
    if not text:
        return None
    # First, look into fenced code blocks.
    for m in re.finditer(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL | re.I):
        obj = parse_jsonish(m.group(1))
        if obj is not None:
            return obj
    # Then try every part with matching braces.
    for span in _balanced_spans(text):
        obj = parse_jsonish(span)
        if obj is not None:
            return obj
    # Finally, try the whole text.
    return parse_jsonish(text)
