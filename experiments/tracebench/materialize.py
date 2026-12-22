"""Writes the files that the methods read."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from trace_ate.core.io import atomic_write_csv, atomic_write_json

log = logging.getLogger(__name__)


def aligned_stories(raw_csv: Path, posts: pd.DataFrame) -> list[str]:
    """The stories in the order of ``posts``; an empty text for a missing one."""
    raw = pd.read_csv(raw_csv, usecols=["post", "story"])
    by_post = dict(zip(raw["post"], raw["story"], strict=True))
    stories = ["" if pd.isna(by_post.get(p)) else str(by_post[p]) for p in posts["post"]]
    missing = sum(s == "" for s in stories)
    if missing:
        log.warning("%d of %d posts have no story body", missing, len(posts))
    return stories


def write_tasks(manifest: dict, labels: np.ndarray, treatment: dict, posts: pd.DataFrame,
                stories: list[str], root: Path) -> None:
    """Write the posts, true effects and text files of every task.

    ``tasks/`` contains only what an analyst could observe. The true effects are in
    ``benchmark/``, so an agent that receives a copy of its task never gets them.
    """
    story_array = np.asarray(stories, dtype=object)
    members = write_indices(manifest["tasks"], labels, treatment, root / "benchmark")
    for k, rows in members.items():
        for domain, idx in rows.items():
            atomic_write_csv(root / f"tasks/task_{k}/{domain}.csv", pd.DataFrame({
                "post_id": posts["post"].to_numpy()[idx], "story": story_array[idx],
                "T": treatment["T"][idx].astype(int), "Y": treatment["Y"][idx].astype(int)}))


def write_indices(tasks: list[dict], labels: np.ndarray, treatment: dict,
                  folder: Path) -> dict[int, dict[str, np.ndarray]]:
    """Write which posts belong to every task, and its true effects. Returns the posts."""
    folder.mkdir(parents=True, exist_ok=True)
    unit_effect = treatment["mu1"] - treatment["mu0"]
    meta, truth, members = [], {"source": [], "target": []}, {}
    for task in tasks:
        k = int(task["task_id"])
        rows = {"source": np.flatnonzero(np.isin(labels, task["source_clusters"])),
                "target": np.flatnonzero(labels == task["target_cluster"])}
        for domain, idx in rows.items():
            np.save(folder / f"indices_{domain}_sim_{k}.npy", idx.astype(np.int64))
            truth[domain].append({"seed": k, "ATE_true": float(unit_effect[idx].mean())})
        members[k] = rows
        meta.append({**task, "n_source": len(rows["source"]), "n_target": len(rows["target"])})
    for domain, entries in truth.items():
        atomic_write_csv(folder / f"ground_truth_ATE_{domain}.csv", pd.DataFrame(entries))
    atomic_write_json(folder / "task_meta.json", meta)
    return members


def encode_bow(stories: list[str], root: Path, block_rows: int = 2048) -> tuple[int, int]:
    """Count the words of every post and write ``features/bow.npy``."""
    from sklearn.feature_extraction.text import CountVectorizer

    vectorizer = CountVectorizer()
    counts = vectorizer.fit_transform(stories).tocsr()
    folder = root / "features"
    folder.mkdir(parents=True, exist_ok=True)
    X = np.lib.format.open_memmap(folder / "bow.npy", mode="w+", dtype=np.float32,
                                  shape=counts.shape)
    for start in range(0, counts.shape[0], block_rows):
        X[start:start + block_rows] = counts[start:start + block_rows].toarray()
    X.flush()
    (folder / "bow_vocabulary.json").write_text(
        json.dumps(vectorizer.get_feature_names_out().tolist()))
    return counts.shape
