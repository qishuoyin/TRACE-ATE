"""The tools that agents can use, and the reading of their tool calls.

Models do not always follow the tool-call format. The parsers here accept the common
deviations, such as calls written as plain text.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .jsonio import extract_tag_payloads, parse_jsonish

TOOL_OUTPUT_LIMIT = 16000       # characters returned by one tool call
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
_PROXY_VARS = ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy")


def truncate(text: str | None, limit: int) -> str:
    """Cut a text to ``limit`` characters and say so."""
    text = text or ""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated, {len(text) - limit} more chars]"


class Sandbox:
    """The working folder of one agent, and the tools that act on it.

    ``read_file`` and ``grep`` refuse paths outside the folder. ``python`` runs code written by
    the model in a separate process.

    .. warning::
       This is not a security boundary. Generated Python code can read any file that your
       account can, so run agents on a machine you can afford to expose.
    """

    def __init__(self, root: Path, *, python_timeout: int = 600,
                 python_threads: int | None = None,
                 read_limit: int | None = TOOL_OUTPUT_LIMIT):
        self.root = Path(root).resolve()
        self.python_timeout = python_timeout
        self.python_threads = python_threads
        self.read_limit = read_limit

    def _resolve(self, path: str) -> Path:
        """The absolute path, or an error if it lies outside the folder."""
        resolved = (self.root / path).resolve()
        if not resolved.is_relative_to(self.root):
            raise PermissionError(f"path {resolved} is outside the sandbox {self.root}")
        return resolved

    def read_file(self, path: str, offset: int = 0, limit: int = 400) -> str:
        """Return ``limit`` lines of a file, from line ``offset`` on."""
        try:
            resolved = self._resolve(path)
        except PermissionError as exc:
            return f"ERROR: {exc}"
        if not resolved.exists():
            return f"ERROR: no such file: {path}"
        try:
            with open(resolved, errors="replace") as handle:
                lines = handle.readlines()
        except OSError as exc:
            return f"ERROR: could not read {path}: {exc}"
        chunk = lines[offset: offset + limit]
        text = (f"[{path}] lines {offset}-{offset + len(chunk)} of {len(lines)}\n"
                + "".join(chunk))
        return text if self.read_limit is None else truncate(text, self.read_limit)

    def grep(self, pattern: str, path: str = ".", flags: str = "") -> str:
        """Search the files for a pattern."""
        try:
            target = self._resolve(path)
        except PermissionError as exc:
            return f"ERROR: {exc}"
        command = ["grep", "-rnI", *(["-i"] if "i" in flags else []),
                   "-e", pattern, str(target)]
        try:
            out = subprocess.run(command, capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return "ERROR: grep timed out"
        return truncate(out.stdout or out.stderr or "(no matches)", TOOL_OUTPUT_LIMIT)

    def python(self, code: str, timeout: int | None = None) -> str:
        """Run code and return what it prints."""
        seconds = self.python_timeout if timeout is None else int(timeout)
        env = {k: v for k, v in os.environ.items() if k.lower() not in _PROXY_VARS}
        if self.python_threads is not None:
            env.update(dict.fromkeys(_THREAD_VARS, str(max(1, self.python_threads))))
        process = subprocess.Popen(
            [sys.executable, "-"], cwd=self.root, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            start_new_session=True, env=env)
        try:
            stdout, stderr = process.communicate(input=code or "", timeout=seconds)
        except subprocess.TimeoutExpired:
            _kill_group(process)
            return f"ERROR: python code timed out after {seconds}s (process group killed)"
        parts = [stdout] if stdout else []
        if stderr:
            parts.append("[stderr]\n" + stderr)
        parts.append(f"[exit code: {process.returncode}]")
        return truncate("\n".join(parts), TOOL_OUTPUT_LIMIT)


def _kill_group(process: subprocess.Popen) -> None:
    """Stop a process and everything it started."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        process.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        pass  # it cannot be stopped right now; do not keep the agent waiting


@dataclass(frozen=True)
class ToolSpec:
    """A tool: its name, its description for the model, and the function behind it."""

    name: str
    description: str
    parameters: dict
    func: Callable[[Sandbox, dict], str]


def _optional_int(value: Any) -> int | None:
    """An integer argument, or None if the model left it empty."""
    return None if value in (None, "") else int(value)


TOOLS: dict[str, ToolSpec] = {
    "read_file": ToolSpec(
        name="read_file",
        description="Read a text file inside the sandbox. Returns numbered line "
                    "window. Use for small inspections; for whole-dataset "
                    "computation use the python tool.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the sandbox."},
                "offset": {"type": "integer", "description": "Start line (0-based).",
                           "default": 0},
                "limit": {"type": "integer", "description": "Number of lines.",
                          "default": 400},
            },
            "required": ["path"],
        },
        func=lambda sb, a: sb.read_file(a["path"], int(a.get("offset", 0)),
                                        int(a.get("limit", 400))),
    ),
    "grep": ToolSpec(
        name="grep",
        description="Recursively search files in the sandbox for a regex pattern.",
        parameters={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regex/text to search for."},
                "path": {"type": "string",
                         "description": "File or dir (default: sandbox root).",
                         "default": "."},
                "flags": {"type": "string", "description": "'i' for case-insensitive.",
                          "default": ""},
            },
            "required": ["pattern"],
        },
        func=lambda sb, a: sb.grep(a["pattern"], a.get("path", "."), a.get("flags", "")),
    ),
    "python": ToolSpec(
        name="python",
        description="Run Python code with cwd=sandbox. Code is passed directly to "
                    "the Python interpreter through stdin, avoiding shell quoting. "
                    "Use this for computing estimates and writing result.json.",
        parameters={
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to run."},
                "timeout": {"type": "integer", "description": "Timeout seconds.",
                            "default": 600},
            },
            "required": ["code"],
        },
        func=lambda sb, a: sb.python(a["code"], _optional_int(a.get("timeout"))),
    ),
}


def execute_tool(name: str, args: dict, sandbox: Sandbox, tools: dict[str, ToolSpec],
                 *, explain_missing: bool = False) -> str:
    """Run a tool. Errors are returned as text, so that the model can react to them.

    With ``explain_missing``, a call without a required argument is answered with an
    explanation instead of a traceback.
    """
    spec = tools.get(name)
    if spec is None:
        return f"ERROR: unknown tool {name}"
    try:
        return spec.func(sandbox, args or {})
    except Exception as exc:
        if explain_missing and isinstance(exc, KeyError):
            return (f"ERROR: tool {name} requires the argument {exc}; "
                    f"got {sorted(args or {})}. Resend the call with it.")
        return f"ERROR: tool {name} failed: {exc}\n{traceback.format_exc(limit=2)}"


def chat_schema(tools: dict[str, ToolSpec]) -> list[dict]:
    """The tool descriptions in the format of the chat API."""
    return [{"type": "function", "function": {"name": t.name, "description": t.description,
                                              "parameters": t.parameters}}
            for t in tools.values()]


# Reading tool calls
def looks_like_tool_call(text: str) -> bool:
    """Whether a text contains a tool call that the server did not recognize."""
    return (text or "").lstrip().lower().startswith(("<tool_call>", "[tool_calls]"))


def _clean_name(name: str, tools: dict[str, ToolSpec]) -> str:
    """Remove the channel markers that gpt-oss models sometimes attach to a tool name."""
    clean = (name or "").split("<|")[0].strip()
    if clean not in tools:
        for word in ("commentary", "analysis", "json", "final"):
            if clean.endswith(word) and clean[:-len(word)] in tools:
                return clean[:-len(word)]
    return clean


def parse_tool_calls(native: list | None, content: str, tools: dict[str, ToolSpec], *,
                     repair_names: bool = True) -> list[dict]:
    """The tool calls of a reply, including those written as ``<tool_call>`` text."""
    calls = [{"id": tc.id,
              "name": _clean_name(tc.function.name, tools) if repair_names else tc.function.name,
              "arguments": tc.function.arguments or "{}", "source": "native"}
             for tc in native or []]
    if calls:
        return calls
    for payload in extract_tag_payloads(content or "", "tool_call"):
        parsed = parse_jsonish(payload)
        for item in parsed if isinstance(parsed, list) else [parsed]:
            if not isinstance(item, dict):
                continue
            call = item if "name" in item else item.get("function")
            if isinstance(call, dict) and call.get("name") in tools:
                calls.append({"id": f"call_text_{int(time.time() * 1000)}_{len(calls)}",
                              "name": call["name"], "arguments": call.get("arguments", {}),
                              "source": "text"})
    return calls


def parse_arguments(arguments: Any) -> dict:
    """The arguments of a call as a dictionary; empty if they cannot be read."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            return {}
    return arguments if isinstance(arguments, dict) else {}


def parse_arguments_strict(arguments: Any, tool: ToolSpec | None) -> dict:
    """The arguments of a call, or a ``ValueError`` that tells the model what to correct.

    Two mistakes are corrected silently: plain text sent to a tool with a single text
    argument, and arguments wrapped in another ``{"name", "arguments"}`` object.
    """
    def bare_text() -> dict | None:
        required = tool.parameters.get("required", []) if tool else []
        if (len(required) == 1 and
                tool.parameters["properties"].get(required[0], {}).get("type") == "string"):
            return {required[0]: arguments}
        return None

    parsed = arguments
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments or "{}")
        except json.JSONDecodeError as exc:
            repaired = None if arguments.lstrip().startswith("{") else bare_text()
            if repaired is not None:
                return repaired
            raise ValueError(f"arguments were not valid JSON ({exc}); resend the call "
                             "with a single well-formed JSON object") from exc
        if not isinstance(parsed, dict):
            repaired = bare_text()
            if repaired is not None:
                return repaired
            raise ValueError("arguments must be a JSON object, "
                             f"got {type(parsed).__name__}")
    if not isinstance(parsed, dict):
        return {}
    if set(parsed) == {"name", "arguments"}:
        inner = parsed["arguments"]
        if isinstance(inner, str):
            try:
                inner = json.loads(inner)
            except json.JSONDecodeError:
                return parsed
        return inner if isinstance(inner, dict) else parsed
    return parsed


def arguments_as_json(arguments: Any) -> str:
    """The arguments as valid JSON, for repeating the call in the conversation."""
    if isinstance(arguments, str):
        return arguments or "{}"
    try:
        return json.dumps(arguments or {})
    except TypeError:
        return "{}"
