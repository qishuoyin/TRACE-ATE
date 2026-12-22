"""What the LLM methods have in common, so that one loop can run them all."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd

from .llm import LLM

SETTINGS = ("transfer", "target_only", "source_only")


@dataclass(frozen=True)
class TextTask:
    """One task as a folder with ``source.csv`` and ``target.csv``.

    Both files have the columns ``post_id``, ``story``, ``T`` and ``Y``. ``setting`` says which
    of them a method may use: ``"transfer"`` both, ``"target_only"`` the target alone, and
    ``"source_only"`` the source alone, whose own ATE is then the one to estimate.
    """

    id: int
    directory: Path
    setting: str = "transfer"

    @property
    def estimand(self) -> str:
        """The population whose ATE is wanted: ``"target"`` or ``"source"``."""
        return "source" if self.setting == "source_only" else "target"

    @property
    def files(self) -> list[str]:
        """Names of the files the method may read."""
        both = ["source.csv", "target.csv"] if self.setting == "transfer" else []
        return both or [f"{self.estimand}.csv"]

    def frame(self, name: str) -> pd.DataFrame:
        """Read one of the files."""
        return pd.read_csv(self.directory / name, keep_default_na=False)

    def frames(self) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """The rows of the wanted population, and the source rows or None."""
        source = self.frame("source.csv") if self.setting == "transfer" else None
        return self.frame(f"{self.estimand}.csv"), source


class LLMMethod:
    """Base class of the LLM methods.

    A subclass names its options in ``Options`` and implements :meth:`run`.
    """

    name: ClassVar[str]
    Options: ClassVar[type]

    def __init__(self, llm: LLM, options: Any):
        self.llm, self.options = llm, options

    def prepare(self, tasks: list[TextTask], output: Path) -> None:
        """Work that all tasks share, done once before the first of them."""

    def run(self, task: TextTask, run_dir: Path, seed: int, llm: LLM) -> dict[str, Any]:
        """Estimate one task.

        Returns a dictionary with at least ``"ate"``, and may save files in ``run_dir``. Raises an
        exception if there is no usable estimate. ``llm`` counts the tokens of this run alone.
        """
        raise NotImplementedError


def finite_float(value: Any) -> float | None:
    """``value`` as a float, or None if it is not a finite number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None
