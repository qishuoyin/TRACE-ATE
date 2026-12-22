"""Output folders, and how an interrupted sweep continues.

A sweep writes::

    <output>/config.json              the settings
    <output>/task_<k>_run_<r>/
        result.json                   the estimate, written last
        nuisances.csv                 pi, mu0 and mu1 for every target row
        ...                           further files of the method

A run is finished if its ``result.json`` exists. Repeating the command skips finished runs
and starts the others again.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from trace_ate import __version__
from trace_ate.core.io import atomic_write_json

_RUN = re.compile(r"task_(\d+)_run_(\d+)$")


class RunStore:
    """The output folder of one sweep."""

    def __init__(self, root: Path | str):
        self.root = Path(root)

    # Writing
    def open(self, method: str, core: dict, scheduling: dict | None = None, *,
             force: bool = False) -> RunStore:
        """Prepare the folder for a sweep with the given settings.

        If it holds results obtained with other settings, stop with an error: one folder must
        not mix them. ``force`` skips this check. ``scheduling`` settings may differ.
        """
        path = self.root / "config.json"
        wanted = json.loads(json.dumps({"method": method, **core}, default=str))
        in_use = any(self.runs()) or (self.root / "keywords.csv").is_file()
        if path.is_file() and in_use:
            stored = json.loads(path.read_text())["config"]
            changed = [f"{k}: {stored.get(k)!r} -> {wanted.get(k)!r}"
                       for k in sorted(set(stored) | set(wanted))
                       if stored.get(k) != wanted.get(k)]
            if changed and not force:
                raise SystemExit(
                    f"error: {self.root} holds results of a different configuration "
                    f"({'; '.join(changed)}). Choose another --output, or pass --force "
                    "to mix them.")
        atomic_write_json(path, {"config": wanted, "scheduling": scheduling or {},
                                 "version": __version__})
        return self

    def run_dir(self, task: int, run: int) -> Path:
        """The folder of one run."""
        return self.root / f"task_{task}_run_{run}"

    def begin(self, task: int, run: int) -> Path:
        """Create an empty folder for a run, removing an unfinished earlier attempt."""
        path = self.run_dir(task, run)
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True)
        return path

    def finish(self, task: int, run: int, result: dict[str, Any]) -> dict:
        """Save the result, which marks the run as finished."""
        result = {"task": int(task), "run": int(run), **result}
        atomic_write_json(self.run_dir(task, run) / "result.json", result)
        return result

    # Reading
    @property
    def config(self) -> dict:
        """The settings of the sweep."""
        path = self.root / "config.json"
        return json.loads(path.read_text())["config"] if path.is_file() else {}

    def result(self, task: int, run: int) -> dict | None:
        """The result of a run, or None if it is not finished."""
        path = self.run_dir(task, run) / "result.json"
        return json.loads(path.read_text()) if path.is_file() else None

    def runs(self) -> Iterator[tuple[int, int]]:
        """All finished runs as ``(task, run)``, in order."""
        found = (_RUN.match(p.parent.name) for p in self.root.glob("task_*/result.json"))
        yield from sorted((int(m[1]), int(m[2])) for m in found if m)

    def results(self) -> list[dict]:
        """The results of all finished runs."""
        return [self.result(task, run) for task, run in self.runs()]
