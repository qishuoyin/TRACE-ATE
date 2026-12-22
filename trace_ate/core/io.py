"""File writers that never leave a half-written file behind.

Each writes to a temporary file next to the destination and then renames it. If a run is
interrupted, the destination holds either the old content or the new one.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, TextIO


def _temporary_path(path: Path) -> Path:
    """A hidden file name next to ``path`` that no other process or thread will use."""
    return path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}."
        f"{uuid.uuid4().hex[:8]}.tmp"
    )


def _atomic_write(path: Path | str, writer: Callable[[TextIO], None]) -> None:
    """Let ``writer`` fill a temporary file, then move it to ``path``."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_path(destination)
    try:
        with open(temporary, "w", encoding="utf-8", newline="") as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        # After a failure, remove the temporary file. After a success it is already gone.
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def atomic_write_text(path: Path | str, text: str) -> None:
    """Write a string as UTF-8."""
    _atomic_write(path, lambda handle: handle.write(text))


def atomic_write_json(
    path: Path | str,
    obj: Any,
    *,
    indent: int | None = 2,
    allow_nan: bool = False,
    default: Callable[[Any], Any] | None = None,
    sort_keys: bool = False,
    trailing_newline: bool = True,
) -> None:
    """Write one JSON document. NaN and infinity are refused, as JSON has no such values."""

    def write(handle: TextIO) -> None:
        json.dump(
            obj,
            handle,
            indent=indent,
            allow_nan=allow_nan,
            default=default,
            sort_keys=sort_keys,
        )
        if trailing_newline:
            handle.write("\n")

    _atomic_write(path, write)


def atomic_write_jsonl(
    path: Path | str,
    records: Iterable[Any],
    *,
    allow_nan: bool = False,
    default: Callable[[Any], Any] | None = None,
    sort_keys: bool = False,
) -> None:
    """Write one JSON object per line."""

    def write(handle: TextIO) -> None:
        for record in records:
            handle.write(
                json.dumps(
                    record,
                    allow_nan=allow_nan,
                    default=default,
                    sort_keys=sort_keys,
                )
            )
            handle.write("\n")

    _atomic_write(path, write)


def atomic_write_csv(path: Path | str, frame: Any, **to_csv_kwargs: Any) -> None:
    """Write a data frame as CSV, without its index."""
    options = {"index": False, **to_csv_kwargs}
    _atomic_write(path, lambda handle: frame.to_csv(handle, **options))
