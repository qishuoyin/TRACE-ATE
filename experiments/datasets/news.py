"""News (Johansson et al., 2016): does the reading device change an opinion on an article?

There are 50 data sets of 5,000 articles, each article given as counts of 3,477 words. We
make the longest 5% of articles the target and the others the source.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

from trace_ate.core import Domain, Task

DEFAULT_ROOT = Path("data/news")


def _read_features(path: Path) -> np.ndarray:
    """Read a ``.x`` file, which lists the non-zero counts as ``row,column,value``."""
    with open(path) as handle:
        n_rows, n_cols, _ = map(int, handle.readline().split(","))
        rows, cols, values = np.loadtxt(handle, delimiter=",", unpack=True, ndmin=2)
    shape = (n_rows, n_cols)
    return coo_matrix((values, (rows.astype(int) - 1, cols.astype(int) - 1)), shape).toarray()


def prepare_news(raw_dir: Path | str, output_dir: Path | str = DEFAULT_ROOT,
                 *, source_fraction: float = 0.95) -> int:
    """Convert the extracted archive to one file per data set; return how many there are."""
    raw_dir, output_dir = Path(raw_dir), Path(output_dir)
    files = sorted(raw_dir.rglob("*.csv.x"))
    if not files:
        raise FileNotFoundError(f"no .csv.x files under {raw_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    truth = []
    for path in files:
        seed = int(path.name.split("_seed_")[1].split(".csv")[0])
        X = _read_features(path)
        # Columns: treatment, factual y, counterfactual y, mu0, mu1.
        T, Y, _, mu0, mu1 = np.loadtxt(path.with_suffix(".y"), delimiter=",", unpack=True)
        if len(X) != len(T):
            raise ValueError(f"feature and outcome rows differ in realization {seed}")
        order = np.argsort(X.sum(axis=1))
        n_source = int(len(X) * source_fraction)
        arrays, row = {}, {"seed": seed}
        for domain, idx in (("source", order[:n_source]), ("target", order[n_source:])):
            arrays.update({f"X_{domain}": X[idx], f"T_{domain}": T[idx], f"Y_{domain}": Y[idx]})
            row[f"ate_{domain}"] = float(np.mean(mu1[idx] - mu0[idx]))
        np.savez_compressed(output_dir / f"news_{seed}.npz", **arrays)
        truth.append(row)
    pd.DataFrame(truth).sort_values("seed").to_csv(output_dir / "ground_truth.csv", index=False)
    return len(files)


class News:
    """The converted News data."""

    name = "news"

    def __init__(self, root: Path | str = DEFAULT_ROOT):
        self.root = Path(root)
        path = self.root / "ground_truth.csv"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run `python -m experiments data news` "
                                    "(see README.md)")
        self._truth = pd.read_csv(path).set_index("seed")

    @property
    def ids(self) -> list[int]:
        return [int(s) for s in self._truth.index]

    @property
    def truth(self) -> dict[int, float]:
        return {int(k): float(v) for k, v in self._truth["ate_target"].items()}

    def load(self, task_id: int) -> Task:
        with np.load(self.root / f"news_{task_id}.npz") as z:
            source, target = (Domain(z[f"X_{d}"], z[f"T_{d}"], z[f"Y_{d}"])
                              for d in ("source", "target"))
        row = self._truth.loc[task_id]
        return Task(task_id, source, target, float(row.ate_target), float(row.ate_source))
