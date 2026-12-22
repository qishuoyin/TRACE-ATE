"""Settings that explain themselves.

The options of a method are a dataclass. Declaring a field with :func:`option` attaches a
help text to it, which ``python -m experiments run METHOD --help`` prints.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from typing import Any


def option(default: Any, help: str = "", *, choices: Iterable | None = None,
           scheduling: bool = False) -> Any:
    """A dataclass field with a help text.

    Args:
        default: default value; lists and dictionaries are copied for every instance.
        help: what the setting does.
        choices: allowed values, if there are only a few.
        scheduling: True if the setting changes speed but not results. Such settings may
            differ when an interrupted sweep is resumed.
    """
    metadata = {"help": help, "choices": tuple(choices) if choices else None,
                "scheduling": scheduling}
    if isinstance(default, (list, dict)):
        return dataclasses.field(default_factory=lambda: type(default)(default),
                                 metadata=metadata)
    return dataclasses.field(default=default, metadata=metadata)
