"""TRACE-Bench: 21 transfer tasks on one pool of posts.

Files::

    data/tracebench/
      posts.csv                      one row per post; this order is used everywhere
      features/<name>.npy            covariates, one row per post
      clusters/treatment_global.npz  T and Y, and the hidden pi, mu0 and mu1
      benchmark/                     the posts of each task, and its true effects
      benchmark_bow/                 the same targets, with sources chosen by word counts
      tasks/task_<k>/                source.csv and target.csv, for the LLM methods

Since every task refers to the same posts, a new text representation needs only one more
file in ``features/``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from trace_ate.core import Domain, Task

DEFAULT_ROOT = Path("data/tracebench")


@lru_cache(maxsize=4)
def _treatment(path: Path) -> dict[str, np.ndarray]:
    """Read the treatment file, once per process."""
    with np.load(path) as arrays:
        return {k: arrays[k] for k in ("T", "Y", "pi", "mu0", "mu1")}


class TraceBench:
    """TRACE-Bench for methods that take a matrix of covariates.

    ``features`` is the name of a file in ``features/`` or the path of any ``.npy`` file with
    one row per post. ``"text"`` returns the stories themselves. ``groups`` is the folder that
    lists the posts of each task: ``benchmark`` or ``benchmark_bow``.
    """

    name = "tracebench"

    def __init__(self, root: Path | str = DEFAULT_ROOT, features: str = "bow",
                 groups: str = "benchmark"):
        if features == "text" and groups != "benchmark":
            raise ValueError("the text files belong to the groups in 'benchmark'")
        self.root, self.features = Path(root), features
        self.index_dir = self.root / groups
        if not self.index_dir.is_dir():
            raise FileNotFoundError(f"{self.index_dir} not found. Build the benchmark with "
                                    "`python -m experiments data tracebench` (see README.md).")
        self._truth = {d: _read_truth(self.index_dir / f"ground_truth_ATE_{d}.csv")
                       for d in ("source", "target")}
        self._X = None

    @property
    def ids(self) -> list[int]:
        return sorted(self._truth["target"])

    def _load_features(self) -> np.ndarray:
        if self._X is None:
            path = Path(self.features)
            if path.suffix != ".npy":
                path = self.root / "features" / f"{self.features}.npy"
            if not path.is_file():
                raise FileNotFoundError(f"feature matrix {path} not found (see README.md)")
            self._X = np.load(path, mmap_mode="r")
            n = len(self._values()["T"])
            if len(self._X) != n:
                raise ValueError(f"{path} has {len(self._X)} rows; the benchmark has {n} posts")
        return self._X

    def load(self, task_id: int) -> Task:
        if self.features == "text":
            domains = {d: self._text_domain(task_id, d) for d in ("source", "target")}
        else:
            X = self._load_features()
            values = self._values()
            domains = {}
            for d in ("source", "target"):
                idx = np.load(self.index_dir / f"indices_{d}_sim_{task_id}.npy")
                domains[d] = Domain(np.asarray(X[idx]), values["T"][idx], values["Y"][idx], idx)
        return Task(task_id, **domains, ate_true=self._truth["target"][task_id],
                    source_ate_true=self._truth["source"][task_id])

    def _values(self) -> dict[str, np.ndarray]:
        """``T``, ``Y``, ``pi``, ``mu0`` and ``mu1`` of all posts."""
        return _treatment(self.root / "clusters/treatment_global.npz")

    def _text_domain(self, task_id: int, domain: str) -> Domain:
        frame = pd.read_csv(self.root / f"tasks/task_{task_id}/{domain}.csv",
                            keep_default_na=False)
        idx = np.load(self.index_dir / f"indices_{domain}_sim_{task_id}.npy")
        if len(frame) != len(idx):
            raise ValueError(f"task {task_id}: {domain}.csv and its index differ in length")
        return Domain(frame["story"].to_numpy(object), frame["T"], frame["Y"], idx)

    def effects(self, rows: np.ndarray) -> np.ndarray:
        """The true effect ``mu1 - mu0`` of the given posts."""
        values = self._values()
        return values["mu1"][rows].astype(float) - values["mu0"][rows].astype(float)

    @property
    def truth(self) -> dict[int, float]:
        """The true target effect of every task."""
        return self._truth["target"]

    @property
    def source_truth(self) -> dict[int, float]:
        """The true source effect of every task."""
        return self._truth["source"]

    def observed(self, task_id: int) -> tuple[np.ndarray, np.ndarray]:
        """``T`` and ``Y`` of a task's target, without loading the covariates."""
        values = self._values()
        rows = self.target_rows(task_id)
        return values["T"][rows], values["Y"][rows]

    def nuisance_truth(self, rows: np.ndarray) -> dict[str, np.ndarray]:
        """The hidden ``pi``, ``mu0`` and ``mu1`` of the given posts."""
        values = self._values()
        return {k: values[k][rows].astype(float) for k in ("pi", "mu0", "mu1")}

    def target_rows(self, task_id: int) -> np.ndarray:
        """The posts of a task's target, in the order of its ``target.csv``."""
        return np.load(self.index_dir / f"indices_target_sim_{task_id}.npy")


def _read_truth(path: Path) -> dict[int, float]:
    """The true effect of every task, from a ``ground_truth_ATE_*.csv`` file."""
    frame = pd.read_csv(path)
    return dict(zip(frame["seed"].astype(int), frame["ATE_true"].astype(float),
                    strict=True))
