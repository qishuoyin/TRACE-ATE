"""TRACE: average treatment effects under distribution shift.

The main entry points are available from the top level::

    from trace_ate import TraceAgent, TraceNN, aipw

Each one is loaded on first use, so PyTorch is needed only for ``TraceNN`` and an
LLM client only for ``TraceAgent``.
"""

from __future__ import annotations

import importlib

from trace_ate.core import Domain, Nuisances, Task, aipw

__version__ = "0.1.0"

_LAZY = {
    "LLM": "trace_ate.agent.llm",
    "ServerOptions": "trace_ate.agent.llm",
    "TraceAgent": "trace_ate.agent.trace_agent",
    "TraceAgentOptions": "trace_ate.agent.trace_agent",
    "TraceNN": "trace_ate.neural",
    "TraceNNConfig": "trace_ate.neural",
}

__all__ = ["Domain", "Nuisances", "Task", "aipw", *_LAZY]


def __getattr__(name: str):
    """Import the module of a name in ``_LAZY`` when the name is first used."""
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(_LAZY[name]), name)
