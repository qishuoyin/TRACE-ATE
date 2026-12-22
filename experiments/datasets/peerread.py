"""PeerRead: does a theorem in a paper change its simulated acceptance?

Papers of 2017 are the target, earlier ones the source. The five tasks are five draws of
the outcomes. :mod:`experiments.peerread.build` explains the construction. Files::

    data/peerread/
      papers.csv                     text, T, Z and E of every paper
      features/bow.npy               word counts, one row per paper
      shift_<s>/ground_truth.csv     true effects when the effect changes by s
      shift_<s>/tasks/task_<k>/      source.csv and target.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from trace_ate.agent.seeds import derive_seed
from trace_ate.core import Domain, Task

DEFAULT_ROOT = Path("data/peerread")
TRAINING_STREAM = (2006, 0, 1)     # seeds of the training runs; see PeerRead.training_seed


class PeerRead:
    """PeerRead with a given shift of the treatment effect.

    ``features`` is ``"bow"`` for word counts or ``"text"`` for the titles and abstracts.
    """

    name = "peerread"

    def __init__(self, root: Path | str = DEFAULT_ROOT, shift: float = 0.0,
                 features: str = "bow"):
        self.root, self.features = Path(root), features
        self.tasks = self.root / f"shift_{shift:g}"
        path = self.tasks / "ground_truth.csv"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run `python -m experiments data peerread` "
                                    "(see README.md)")
        self._truth = pd.read_csv(path).set_index("seed")
        self._row_of = None     # row of each paper in papers.csv, read when first needed
        self._X = None          # word counts, read when first needed

    @property
    def ids(self) -> list[int]:
        return [int(k) for k in self._truth.index]

    @property
    def truth(self) -> dict[int, float]:
        return {int(k): float(v) for k, v in self._truth["ate_target"].items()}

    @staticmethod
    def training_seed(seed: int, run: int, task_id: int) -> int:
        """The seed of one training run, drawn from PeerRead's own stream of seeds."""
        return derive_seed(seed, *TRAINING_STREAM, task_id, *([run] if run else []))

    def load(self, task_id: int) -> Task:
        source, target = (self._domain(task_id, d) for d in ("source", "target"))
        row = self._truth.loc[task_id]
        return Task(task_id, source, target, float(row.ate_target), float(row.ate_source))

    def _domain(self, task_id: int, name: str) -> Domain:
        frame = pd.read_csv(self.tasks / f"tasks/task_{task_id}/{name}.csv",
                            keep_default_na=False)
        if self._row_of is None:
            ids = pd.read_csv(self.root / "papers.csv", usecols=["post_id"])["post_id"]
            self._row_of = pd.Series(np.arange(len(ids)), index=ids)
        rows = self._row_of.loc[frame["post_id"]].to_numpy()
        if self.features == "text":
            return Domain(frame["story"].to_numpy(object), frame["T"], frame["Y"], rows)
        if self._X is None:
            self._X = np.load(self.root / "features" / f"{self.features}.npy", mmap_mode="r")
        return Domain(np.asarray(self._X[rows]), frame["T"], frame["Y"], rows)
