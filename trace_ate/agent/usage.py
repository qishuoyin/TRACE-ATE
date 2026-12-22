"""Counts of the requests sent to a model and of the tokens they used."""

from __future__ import annotations

import threading


class TokenUsage:
    """Counts requests and tokens, in total and by role (predictions or agents)."""

    FIELDS = ("requests", "input", "output", "cached_input")

    def __init__(self):
        self._lock = threading.Lock()
        self.totals = {name: 0 for name in self.FIELDS}
        self.by_role: dict = {}

    @staticmethod
    def _get(obj, name, default=0):
        if obj is None:
            return default
        if isinstance(obj, dict):
            value = obj.get(name, default)
        else:
            value = getattr(obj, name, default)
        return default if value is None else value

    def add_response(self, response, *, role: str = "total") -> None:
        """Count one reply. Servers that report no token numbers still add to the requests."""
        usage = getattr(response, "usage", None)
        details = self._get(usage, "prompt_tokens_details", None)
        delta = {
            "requests": 1,
            "input": int(self._get(usage, "prompt_tokens")),
            "output": int(self._get(usage, "completion_tokens")),
            "cached_input": int(self._get(details, "cached_tokens")),
        }
        self.add(delta, role=role)

    def add(self, delta: dict, *, role: str = "total") -> None:
        """Add counts to the totals and to those of ``role``."""
        with self._lock:
            bucket = self.by_role.setdefault(role, {n: 0 for n in self.FIELDS})
            for name in self.FIELDS:
                value = int(delta.get(name, 0) or 0)
                self.totals[name] += value
                bucket[name] += value

    def as_dict(self) -> dict:
        """The counts as a dictionary."""
        with self._lock:
            return {**self.totals,
                    "by_role": {r: dict(v) for r, v in self.by_role.items()}}

