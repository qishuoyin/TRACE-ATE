"""Settings from the command line and from JSON files.

The options of every method are a dataclass (:mod:`trace_ate.options`). This module turns
such a class into command-line flags, and checks the values read from a file against it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import types
import typing
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


def parse_int_list(text: str) -> list[int]:
    """Read a list of integers: ``"1,3,5-8"`` is ``[1, 3, 5, 6, 7, 8]``."""
    out: list[int] = []
    for part in filter(None, (p.strip() for p in text.split(","))):
        first, dash, last = part.partition("-")
        out.extend(range(int(first), int(last) + 1) if dash else [int(first)])
    return out


def _unwrap(hint: Any) -> tuple[Any, bool]:
    """Split a type such as ``int | None`` into ``int`` and whether None is allowed."""
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        inner = [a for a in typing.get_args(hint) if a is not type(None)]
        if len(inner) == 1:
            return inner[0], True
    return hint, False


def _parse(kind: Any, text: str) -> Any:
    """Convert a command-line text to the type of its option."""
    if kind == list[int]:
        return parse_int_list(text)
    if typing.get_origin(kind) is tuple:
        return tuple(float(p) for p in text.split(","))
    return kind(text)


def _coerce(value: Any, hint: Any, name: str) -> Any:
    """Check a value from a JSON file against the type of its option."""
    kind, optional = _unwrap(hint)
    if value is None:
        if optional:
            return None
        raise ValueError(f"{name} may not be null")
    if kind is bool or isinstance(value, bool):
        if not (kind is bool and isinstance(value, bool)):
            raise ValueError(f"{name}: expected {getattr(kind, '__name__', kind)}, got {value!r}")
        return value
    if kind in (int, float) and isinstance(value, (int, float)):
        if kind is int and value != int(value):
            raise ValueError(f"{name}: expected an integer, got {value!r}")
        return kind(value)
    if typing.get_origin(kind) in (list, tuple) and isinstance(value, (list, tuple)):
        return typing.get_origin(kind)(value)
    if kind in (str, Path) and isinstance(value, (str, Path)):
        return kind(value)
    if isinstance(value, str):
        return _parse(kind, value)
    raise ValueError(f"{name}: expected {kind}, got {value!r}")


def add_flags(parser: argparse.ArgumentParser, cls: type) -> None:
    """Add one command-line flag per field of ``cls``.

    Only flags that are actually given appear in the result, so a file can supply the rest.
    """
    group = parser.add_argument_group(cls.__doc__.strip().splitlines()[0].rstrip(".")
                                      if cls.__doc__ else cls.__name__)
    hints = typing.get_type_hints(cls)
    for f in dataclasses.fields(cls):
        kind, optional = _unwrap(hints[f.name])
        default = (f.default if f.default is not dataclasses.MISSING
                   else f.default_factory() if f.default_factory is not dataclasses.MISSING
                   else "required")
        help_text = " ".join(filter(None, [f.metadata.get("help", ""), f"[{default}]"]))
        flag = "--" + f.name.replace("_", "-")
        shared = dict(dest=f.name, default=argparse.SUPPRESS,
                      help=help_text.replace("%", "%%"))
        if kind is bool:
            group.add_argument(flag, action=argparse.BooleanOptionalAction, **shared)
        else:
            def convert(text: str, kind=kind, optional=optional):
                return None if optional and text.lower() == "none" else _parse(kind, text)
            convert.__name__ = getattr(kind, "__name__", "value")
            group.add_argument(flag, type=convert, choices=f.metadata.get("choices"),
                               metavar=None if f.metadata.get("choices") else
                               f.name.upper(), **shared)


def build(classes: Iterable[type], values: Mapping[str, Any], *, origin: str = "options"
          ) -> list[Any]:
    """Create the option objects from a dictionary; unknown names are an error."""
    classes = list(classes)
    fields = [{f.name: f for f in dataclasses.fields(cls)} for cls in classes]
    known = set().union(*fields)
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"{origin}: unknown option(s) {unknown}; known: {sorted(known)}")
    built = []
    for cls, names in zip(classes, fields, strict=True):
        hints = typing.get_type_hints(cls)
        chosen = {k: _coerce(v, hints[k], k) for k, v in values.items() if k in names}
        for key, value in chosen.items():
            choices = names[key].metadata.get("choices")
            if choices and value is not None and value not in choices:
                raise ValueError(f"{origin}: {key} must be one of {choices}, got {value!r}")
        built.append(cls(**chosen))
    return built


def option_names(classes: Iterable[type]) -> set[str]:
    """Names of all options of the given classes."""
    return {f.name for cls in classes for f in dataclasses.fields(cls)}


def read_config(path: Path | str | None) -> dict[str, Any]:
    """Read a JSON file; None gives an empty dictionary."""
    if path is None:
        return {}
    values = json.loads(Path(path).read_text())
    if not isinstance(values, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return values


def split_scheduling(*instances: Any) -> tuple[dict, dict]:
    """Separate the settings that affect results from those that affect only speed."""
    core, scheduling = {}, {}
    for instance in instances:
        for f in dataclasses.fields(instance):
            value = getattr(instance, f.name)
            value = str(value) if isinstance(value, Path) else value
            (scheduling if f.metadata.get("scheduling") else core)[f.name] = value
    return core, scheduling
