"""PeerRead with a change of the treatment effect over time.

The rows are 11,778 computer-science papers of the PeerRead corpus (Kang et al., 2018), in
the semi-synthetic setting of CausalBERT (Veitch, Sridhar and Blei, 2020):

* text: the title and the abstract;
* ``T``: 1 if the word "Theorem" occurs in the full paper (real);
* ``Z``: 1 if the title contains a fashionable term such as "deep" or "neural" (real);
* ``E``: 1 if the abstract reports an empirical evaluation
  (:mod:`experiments.peerread.evidence`; real);
* ``Y``: a simulated acceptance, with probability ``sigmoid(0.25 T + 5 (pi_Z - 0.2))``, where
  ``pi_Z`` is the share of ``T = 1`` among papers with the same ``Z``.

Papers submitted before 2017 are the source, those of 2017 the target. In the target, the
treatment also adds ``shift * E`` to the logit. With ``shift = 0``, source and target follow
the same outcome model.

Each task is one draw of all outcomes. For the same task, the source is the same for every
shift, and the target outcomes use the same random numbers.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from trace_ate.agent.seeds import rng
from trace_ate.core.io import atomic_write_csv

from .evidence import canonicalize, extract_empirical_evidence

log = logging.getLogger(__name__)

N_PAPERS = 11_778
TARGET_YEAR = 2017
SHIFTS = (0.0, 1.0)
CONFOUNDING, TREATMENT, CENTER = 5.0, 0.25, 0.2

SEED = 20261111
# Streams of the random numbers, followed by the number of the task.
SOURCE_STREAM = (2003, 0, 1)
TARGET_STREAM = (2004, 0, 1)


def build(raw: Path | str, root: Path | str, *, shifts: Sequence[float] = SHIFTS,
          n_tasks: int = 5) -> dict[float, float]:
    """Read the PeerRead checkout ``raw`` and write the benchmark to ``root``.

    Returns the true target ATE for every shift.
    """
    root = Path(root)
    papers = read_papers(raw)
    if len(papers) != N_PAPERS:
        log.warning("found %d papers; the benchmark of the paper has %d", len(papers), N_PAPERS)
    atomic_write_csv(root / "papers.csv", papers)
    write_features(papers["story"], root / "features/bow.npy")
    return {shift: write_tasks(papers, root / folder(shift), shift, n_tasks) for shift in shifts}


def folder(shift: float) -> str:
    """The folder of one shift, e.g. ``shift_1``."""
    return f"shift_{shift:g}"


# Papers
def contains_theorem(review: dict, parsed: dict) -> bool:
    """Whether "Theorem" occurs as a word in the paper, counted as in CausalBERT's code."""
    meta = parsed["metadata"]
    sections = {str(s["heading"]): s["text"] for s in meta["sections"] or []}
    content = " ".join([
        review["title"], review["abstract"], " ".join(meta["authors"] or []),
        " ".join(e.split("@")[1].replace(".", "_") for e in meta["emails"]),
        *(sections[heading] for heading in sorted(sections))])
    return "Theorem" in re.sub("\n([0-9]*\n)+", "\n", content).split(" ")


def has_buzzword(title: str) -> bool:
    """Whether the title contains a fashionable term, as defined by CausalBERT."""
    title = title.lower()
    return any(word in title for word in ("deep", "neural", "embed", "gan", "adversarial net"))


def read_papers(raw: Path | str) -> pd.DataFrame:
    """One row per paper: its text, ``T``, ``Z`` and ``E``, in the order of the arXiv ids."""
    files = sorted(Path(raw).glob("data/arxiv.cs.*_2007-2017/*/reviews/*.json"))
    if not files:
        raise FileNotFoundError(f"no papers under {raw}/data/arxiv.cs.*; see README.md")
    rows = []
    for path in files:
        review = json.loads(path.read_text(encoding="utf-8"))
        parsed = path.parents[1] / "parsed_pdfs" / f"{review['id']}.pdf.json"
        date = datetime.strptime(review["DATE_OF_SUBMISSION"], "%d-%b-%Y")
        abstract = canonicalize(review["abstract"].replace("\n", " "))
        rows.append({
            # The prefix keeps ids such as 1705.10000 from being read as numbers.
            "post_id": f"arXiv:{review['id']}", "date": f"{date:%Y-%m-%d}", "year": date.year,
            "story": f"Title: {canonicalize(review['title'])}\n\nAbstract: {abstract}",
            "T": int(contains_theorem(review, json.loads(parsed.read_text(encoding="utf-8")))),
            "Z": int(has_buzzword(review["title"])),
            "E": extract_empirical_evidence(abstract).E})
    return pd.DataFrame(rows).sort_values("post_id").reset_index(drop=True)


def write_features(texts: pd.Series, path: Path) -> None:
    """Write the word counts of every paper."""
    from sklearn.feature_extraction.text import CountVectorizer

    counts = CountVectorizer().fit_transform(texts).tocsr()
    path.parent.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=counts.shape)
    for start in range(0, len(out), 2048):
        out[start:start + 2048] = counts[start:start + 2048].toarray()
    out.flush()


# Outcomes
def outcome_probabilities(papers: pd.DataFrame, shift: float) -> tuple[np.ndarray, np.ndarray]:
    """``mu0`` and ``mu1`` of every paper, given its place in the source or the target."""
    T, Z, E = (papers[c].to_numpy(int) for c in ("T", "Z", "E"))
    share_treated = np.array([T[Z == z].mean() for z in (0, 1)])
    logit = CONFOUNDING * (share_treated[Z] - CENTER)
    change = shift * E * (papers["year"].to_numpy() == TARGET_YEAR)
    return 1 / (1 + np.exp(-logit)), 1 / (1 + np.exp(-(TREATMENT + logit + change)))


def draw_outcomes(papers: pd.DataFrame, shift: float, task: int) -> np.ndarray:
    """One draw of ``Y`` for every paper."""
    mu0, mu1 = outcome_probabilities(papers, shift)
    in_target = papers["year"].to_numpy() == TARGET_YEAR
    uniform = np.where(in_target, rng(SEED, *TARGET_STREAM, task).uniform(size=len(papers)),
                       rng(SEED, *SOURCE_STREAM, task).uniform(size=len(papers)))
    return (uniform < np.where(papers["T"] == 1, mu1, mu0)).astype(int)


def write_tasks(papers: pd.DataFrame, root: Path, shift: float, n_tasks: int) -> float:
    """Write the tasks of one shift and return their true target ATE."""
    mu0, mu1 = outcome_probabilities(papers, shift)
    populations = {"source": (papers["year"] < TARGET_YEAR).to_numpy(),
                   "target": (papers["year"] == TARGET_YEAR).to_numpy()}
    truth = {f"ate_{name}": float((mu1 - mu0)[rows].mean()) for name, rows in populations.items()}
    for task in range(1, n_tasks + 1):
        table = papers[["post_id", "story", "T"]].assign(Y=draw_outcomes(papers, shift, task))
        for name, rows in populations.items():
            atomic_write_csv(root / f"tasks/task_{task}/{name}.csv", table[rows])
    atomic_write_csv(root / "ground_truth.csv",
                     pd.DataFrame([{"seed": k, **truth} for k in range(1, n_tasks + 1)]))
    return truth["ate_target"]
