"""Compare a report with the numbers printed in the paper.

The paper's tables are in ``experiments/paper_tables``, one CSV file per table, with the
rows and columns of our reports.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

PAPER_TABLES = Path(__file__).parents[1] / "paper_tables"
_NUMBER = re.compile(r"-?\d+(?:\.(\d+))?")


def _numbers(cell) -> list[tuple[float, int]]:
    """The numbers in a cell, each with its number of decimals."""
    return [(float(m.group(0)), len(m.group(1) or "")) for m in _NUMBER.finditer(str(cell))]


def compare_with_paper(frame: pd.DataFrame, name: str) -> str:
    """One sentence on how the table ``frame`` agrees with the paper's table ``name``.

    A value agrees if it is equal after rounding to the paper's number of decimals. Standard
    errors, in parentheses, are random and may differ by 1 in the last decimal.
    """
    path = PAPER_TABLES / f"{name}.csv"
    if not path.is_file() or frame.empty:
        return ""
    key = frame.columns[0]
    paper = pd.read_csv(path, dtype=str, keep_default_na=False).set_index(key)
    ours = frame.set_index(frame[key].astype(str))
    n_equal, different = 0, []
    for row in paper.index:
        for column in paper.columns:
            printed = _numbers(paper.loc[row, column])
            if not printed or row not in ours.index or column not in ours.columns:
                continue
            found = _numbers(ours.loc[row, column])
            if not found:       # not run yet
                continue
            for i, ((expected, digits), (value, _)) in enumerate(
                    zip(printed, found, strict=False)):
                unit = 10.0 ** -digits
                if abs(round(value, digits) - expected) <= (1.01 if i else 0.01) * unit:
                    n_equal += 1
                else:
                    label = ", ".join(filter(None, (row, column, "standard error" if i else "")))
                    different.append(f"{label}: {value:.{digits}f}, in the paper "
                                     f"{expected:.{digits}f}")
    total = n_equal + len(different)
    if not total:
        return ""
    text = f"Compared with the paper: {n_equal} of {total} numbers agree."
    return text + "".join(f"\n- {line}" for line in different)
