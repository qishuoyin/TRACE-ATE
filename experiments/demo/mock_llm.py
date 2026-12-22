r"""A scripted replacement for an LLM, for the demo and the tests.

It knows the sentences used in :mod:`experiments.demo.benchmark` and predicts from them,
with systematic errors. When asked to rewrite a context, it adds a correction based on the
mistakes it is shown, and it follows that correction in later predictions. It needs no
network, and the same prompt always gets the same answer.

Use it with any command that needs a model::

    python -m experiments run trace_agent --data data/demo \
        --backend-factory experiments.demo.mock_llm:MockLLM
"""

from __future__ import annotations

import hashlib
import json
import re
from types import SimpleNamespace

import numpy as np

from experiments.demo.benchmark import CUES, TREATMENT_LOGIT
from trace_ate.agent.backends import Backend
from trace_ate.agent.usage import TokenUsage

_STORY = re.compile(r"story[^\n]*:\n---\n(.*?)\n---(?=\n\n|\Z)", re.S)
_CORRECTION = re.compile(r"raise (pi|mu) by ([+-]?\d+\.\d+) logits")
_CONTEXT = re.compile(r"<current_context>\n(.*?)\n</current_context>", re.S)


def _noise(text: str, scale: float) -> float:
    """A fixed pseudo-random number in [-scale/2, scale/2), computed from the text."""
    digest = hashlib.sha256(text.encode()).digest()
    return scale * (int.from_bytes(digest[:4], "big") / 2**32 - 0.5)


def _percent(logit: float) -> int:
    """A probability in percent, rounded, from its log odds."""
    return round(100 / (1 + np.exp(-logit)))


class MockLLM(Backend):
    """Answers predictions and plays the agents."""

    def __init__(self) -> None:
        self.usage = TokenUsage()
        completions = SimpleNamespace(create=self._create)
        self.agent_client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    def view(self) -> MockLLM:
        return MockLLM()

    # Predictions
    def run_batch(self, prompts, *, seeds=None, cancel=None, **_) -> list[str]:
        replies = [self._answer(system, user) for system, user in prompts]
        for (system, user), reply in zip(prompts, replies, strict=True):
            self._charge("predict", system + user, reply)
        return replies

    def _answer(self, system: str, user: str) -> str:
        """Predict one post."""
        if '"phrases"' in system:
            return json.dumps({"phrases": [" ".join(c.split()[:4]) for c in CUES if c in user]})
        match = _STORY.search(user)
        story = match[1] if match else user
        cues = [weights for cue, weights in CUES.items() if cue in story]
        shift = {arm: float(value) for arm, value in _CORRECTION.findall(system)}
        if '"mu0"' in user:
            # Systematic errors: estimates are too extreme and ignore the shift in the target.
            logit = 1.3 * sum(w for _, w in cues) - 0.5 + shift.get("mu", 0) + _noise(story, 0.6)
            return json.dumps({"mu0": _percent(logit), "mu1": _percent(logit + TREATMENT_LOGIT)})
        logit = 1.6 * sum(w for w, _ in cues) - 0.9 + shift.get("pi", 0) + _noise(story, 0.8)
        return json.dumps({"pi": _percent(logit)})

    # Agents
    def _create(self, *, messages, **_):
        """Reply to an agent's message, with a tool call or a final answer."""
        system, user = messages[0]["content"], messages[1]["content"]
        turn = sum(m["role"] == "assistant" for m in messages)
        if "<context>" in system:
            reply = self._message(text=self._revise(user))
        elif "acting as the PLANNER" in system:
            reply = self._message(text="1. Load target.csv. 2. Fit an outcome model per arm. "
                                       "3. Average the predicted differences and report them.")
        elif "You are the executor" in system:
            reply = (self._message(call=("python", {"code": _EXECUTOR_CODE})) if turn == 0
                     else self._message(text="Done; result.json is written."))
        elif "Available read-only tool: `read`" in system:
            reply = (self._message(call=("read", {"file": "target.csv", "start": 0, "n": 20}))
                     if turn == 0 else self._message(text='<answer>{"ate": 0.05}</answer>'))
        else:
            reply = self._message(text='{"ate": 0.05}')
        self._charge("agent", system + user, str(reply))
        return SimpleNamespace(choices=[SimpleNamespace(message=reply)], usage=None)

    @staticmethod
    def _message(text: str = "", call: tuple[str, dict] | None = None):
        calls = None
        if call:
            function = SimpleNamespace(name=call[0], arguments=json.dumps(call[1]))
            calls = [SimpleNamespace(id="call_0", function=function)]
        return SimpleNamespace(content=text, tool_calls=calls)

    @staticmethod
    def _revise(user: str) -> str:
        """Write a context whose correction reduces the mistakes shown in the prompt."""
        failures = [json.loads(line) for line in user.splitlines()
                    if line.startswith('{"example"')]
        context = _CONTEXT.search(user)[1]
        arm = failures[0]["arm"] if failures else "pi"
        residual = float(np.mean([f["actual"] - f["predicted"] for f in failures] or [0.0]))
        previous = {a: float(v) for a, v in _CORRECTION.findall(context)}.get(arm, 0.0)
        kept = _CORRECTION.sub("", context).replace("Correction: .", "").rstrip()
        return (f"<context>{kept}\nCorrection: raise {arm} by "
                f"{previous + 0.8 * residual:+.3f} logits.</context>")

    def _charge(self, role: str, prompt: str, reply: str) -> None:
        self.usage.add({"requests": 1, "input": len(prompt) // 4, "output": len(reply) // 4},
                       role=role)


_EXECUTOR_CODE = """
import json, pandas as pd
frame = pd.read_csv("target.csv")
arms = frame.groupby("T")["Y"].mean()
ate = float(arms[1] - arms[0])
json.dump({"ate": ate, "method": "outcome regression without covariates"},
          open("result.json", "w"), allow_nan=False)
print("FINAL_ATE:", ate)
"""
