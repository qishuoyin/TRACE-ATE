"""A tiny benchmark with generated stories, for the demo and the tests.

It has the same files as TRACE-Bench, so every command works on it. A story is a list of
simple sentences. Each sentence changes the propensity, the outcome, or both, and some of
them affect the outcome differently in the target.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ROOT = Path("data/demo")

# Sentence: (effect on the log odds of treatment, effect on the log odds of the outcome)
CUES = {
    "I raised my voice at dinner": (0.9, 1.1),
    "I had promised to help": (0.5, 0.8),
    "my sister was in tears": (0.7, 0.5),
    "I apologized the same evening": (-0.6, -1.0),
    "they had never asked me first": (-0.5, -0.9),
    "money was already tight": (0.0, -0.6),
    "we have been friends since school": (0.4, 0.0),
    "nobody else seemed to mind": (-0.4, 0.2),
}
SHIFTED = ("money was already tight", "I had promised to help")
FILLER = ("It was a long week.", "I still think about it.", "There is more to it, of course.",
          "This happened last spring.", "My partner disagrees with me.")
TREATMENT_LOGIT = 0.35


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def outcome_logit(present: np.ndarray, shifted: bool) -> np.ndarray:
    """The log odds of ``Y = 1``, given the sentences in a story."""
    weights = np.array([w for _, w in CUES.values()])
    if shifted:
        weights = weights + np.array([1.2 if cue in SHIFTED else 0.0 for cue in CUES])
    return present @ weights - 0.6


def make_demo_benchmark(root: Path | str = DEFAULT_ROOT, *, n_tasks: int = 2,
                        n_source: int = 240, n_target: int = 90, seed: int = 2026) -> Path:
    """Write the benchmark to ``root`` and return its path."""
    root, rng = Path(root), np.random.default_rng(seed)
    for folder in ("features", "clusters", "benchmark"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    stories, columns, index, truth = [], [], {}, {"source": [], "target": []}
    for task in range(1, n_tasks + 1):
        for domain, n in (("source", n_source), ("target", n_target)):
            start = len(stories)
            present = (rng.random((n, len(CUES))) < 0.4).astype(int)
            pi = np.clip(_sigmoid(present @ [w for w, _ in CUES.values()] - 0.4), 0.1, 0.9)
            base = outcome_logit(present, shifted=domain == "target")
            mu0, mu1 = _sigmoid(base), _sigmoid(base + TREATMENT_LOGIT)
            t = (rng.random(n) < pi).astype(int)
            y = (rng.random(n) < np.where(t == 1, mu1, mu0)).astype(int)
            for i, row in enumerate(present):
                cues = [cue for cue, on in zip(CUES, row, strict=True) if on]
                rng.shuffle(cues)
                body = ". ".join([*cues, f"This is story {start + i}"])
                stories.append(f"{rng.choice(FILLER)} {body}.")
            columns.append(np.column_stack([t, y, pi, mu0, mu1]))
            index[task, domain] = np.arange(start, start + n)
            truth[domain].append({"seed": task, "ATE_true": float(np.mean(mu1 - mu0))})

    t, y, pi, mu0, mu1 = np.concatenate(columns).T
    posts = pd.DataFrame({"post_id": [f"demo_{i:05d}" for i in range(len(stories))],
                          "story": stories})
    posts.to_csv(root / "posts.csv", index=False)
    vocabulary = sorted({w for s in stories for w in s.lower().replace(".", "").split()
                         if not w.isdigit()})
    bow = np.array([[s.lower().replace(".", "").split().count(w) for w in vocabulary]
                    for s in stories], dtype=np.float32)
    np.save(root / "features/bow.npy", bow)
    np.savez(root / "clusters/treatment_global.npz", T=t.astype(np.int64),
             Y=y.astype(np.int64), pi=pi, mu0=mu0, mu1=mu1)
    for (task, domain), rows in index.items():
        np.save(root / f"benchmark/indices_{domain}_sim_{task}.npy", rows)
        folder = root / "tasks" / f"task_{task}"
        folder.mkdir(parents=True, exist_ok=True)
        posts.iloc[rows].assign(T=t[rows].astype(int), Y=y[rows].astype(int)).to_csv(
            folder / f"{domain}.csv", index=False)
    for domain, rows in truth.items():
        pd.DataFrame(rows).to_csv(root / f"benchmark/ground_truth_ATE_{domain}.csv", index=False)
    (root / "benchmark/task_meta.json").write_text(json.dumps(
        [{"seed": k, "n_source": n_source, "n_target": n_target}
         for k in range(1, n_tasks + 1)], indent=2) + "\n")
    return root
