"""Run several pieces of work at the same time."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_EXCEPTION, CancelledError, ThreadPoolExecutor, wait
from threading import Event


def map_units(fn: Callable, items: Sequence, *, workers: int, labels: Sequence[str],
              cancel: Event) -> list:
    """Return ``[fn(item) for item in items]``, computed by ``workers`` threads.

    If one piece fails, ``cancel`` is set so that the others stop, and its error is raised
    together with its label.
    """
    def run(item, label):
        if cancel.is_set():
            raise CancelledError(f"{label} cancelled before start")
        try:
            return fn(item)
        except BaseException as exc:
            exc.add_note(f"raised by learning unit {label!r}")
            raise

    items = list(items)
    if workers <= 1 or len(items) <= 1:
        return [run(item, label) for item, label in zip(items, labels, strict=True)]
    with ThreadPoolExecutor(min(workers, len(items)), thread_name_prefix="learn") as pool:
        futures = [pool.submit(run, item, label)
                   for item, label in zip(items, labels, strict=True)]
        done, pending = wait(futures, return_when=FIRST_EXCEPTION)
        if any(f.exception() is not None for f in done):
            cancel.set()
            for future in pending:
                future.cancel()
    errors = [f.exception() for f in futures if not f.cancelled() and f.exception()]
    if errors:
        # Report the piece that failed, not those that stopped because of it.
        raise next((e for e in errors if not isinstance(e, CancelledError)), errors[0])
    return [f.result() for f in futures]
