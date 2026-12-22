"""The five stages of the construction, in order.

``embed``    embed every post
``label``    give every post a topic, with an LLM
``cluster``  group similar topics
``tasks``    choose source and target groups, and draw the treatment
``bow``      count words, and choose the source groups again by word counts

Each stage reads the files of the earlier ones, so stages can be run one at a time, and an
interrupted build can be continued.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from trace_ate.core.io import atomic_write_json

from .clustering import assign_post_topics, cluster_topic_strings_bertopic
from .materialize import aligned_stories, encode_bow, write_indices, write_tasks
from .task_generation import (
    assemble_tasks,
    choose_sources,
    compute_cluster_centroids,
    materialize_treatment,
    pairwise_distances,
)

log = logging.getLogger(__name__)
STAGES = ("embed", "label", "cluster", "tasks", "bow")
RAW_CSV = "fiona-aita-verdicts.csv"


def build(config: dict, root: Path | str, stages=STAGES, *, raw_csv: Path | None = None,
          backend_factory: Callable | None = None) -> None:
    """Run the given stages.

    ``backend_factory`` returns a connection to the LLM; only ``label`` needs it.
    """
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise ValueError(f"unknown stage(s): {sorted(unknown)}")
    root = Path(root)
    raw_csv = Path(raw_csv) if raw_csv else root / RAW_CSV
    if not raw_csv.is_file():
        raise FileNotFoundError(f"{raw_csv} not found; see README.md")
    clusters = root / "clusters"
    clusters.mkdir(parents=True, exist_ok=True)

    if "embed" in stages:
        from .embeddings import process_dataset
        process_dataset(raw_csv, root, **config["embedding"])
    posts = pd.read_csv(root / "posts.csv")

    topics_path = clusters / "post_topics.json"
    if "label" in stages:
        _label(posts, raw_csv, topics_path, config, backend_factory)
    if "cluster" in stages:
        topics = _read_topics(topics_path, len(posts))
        cluster_topic_strings_bertopic(topics, clusters / "bertopic_clusters.json",
                                       **config["clustering"])
    if "tasks" in stages:
        labels = json.loads((clusters / "bertopic_clusters.json").read_text())["labels"]
        _tasks(posts, np.asarray(labels, dtype=np.int64), raw_csv, root, config)
    if "bow" in stages:
        shape = encode_bow(aligned_stories(raw_csv, posts), root)
        log.info("bag-of-words matrix: %d posts, %d words", *shape)
        _word_count_groups(root, config)


def _read_topics(path: Path, n: int) -> list[str]:
    """Read the topic of every post; raise an error if any is missing."""
    cache = json.loads(path.read_text()) if path.exists() else {}
    missing = n - sum(str(i) in cache for i in range(n))
    if missing:
        raise ValueError(f"{missing} posts have no topic label in {path}; run stage 'label'")
    return [cache[str(i)] for i in range(n)]


def _label(posts, raw_csv, topics_path, config, backend_factory) -> None:
    """Stage ``label``."""
    try:
        _read_topics(topics_path, len(posts))
        log.info("every post is already labelled")
        return
    except ValueError:
        if backend_factory is None:
            raise ValueError("stage 'label' needs an LLM server; pass --base-url") from None
    backend = backend_factory()
    try:
        assign_post_topics(aligned_stories(raw_csv, posts), backend, topics_path,
                           label_max_tokens=config["labeling"]["label_max_tokens"])
    finally:
        backend.shutdown()


def _tasks(posts, labels, raw_csv, root: Path, config: dict) -> None:
    """Stage ``tasks``."""
    Z, centroids, sizes, eig = compute_cluster_centroids(
        labels, root / "features/late_chunk.npy", n_pca=config["pca_dim"])
    if not len(posts) == len(labels) == len(Z):
        raise ValueError("posts, embeddings and cluster labels must have equal row counts")
    manifest, distances = assemble_tasks(centroids, sizes, **config["pairing"])
    treatment, propensity, calibration = materialize_treatment(
        Z, labels, len(sizes), eig, posts,
        cluster_seed=config["cluster_seed"], treatment_seed=config["treatment_seed"])
    manifest["config"] = config
    manifest["propensity_calibration"] = calibration

    clusters = root / "clusters"
    np.savez_compressed(clusters / "assignments.npz", labels=labels.astype(np.int32),
                        centroids=centroids, sizes=sizes)
    np.save(clusters / "pca_scores.npy", Z)
    np.save(clusters / "distance_matrix.npy", distances)
    np.savez_compressed(clusters / "treatment_global.npz", **treatment)
    np.savez_compressed(clusters / "propensity_global.npz", **propensity)
    atomic_write_json(clusters / "manifest.json", manifest)
    write_tasks(manifest, labels, treatment, posts, aligned_stories(raw_csv, posts), root)


def _word_count_groups(root: Path, config: dict) -> None:
    """Write ``benchmark_bow``: the same targets, with sources that differ in their words.

    ``benchmark`` measures the distance between topics by their embeddings. Methods that see
    word counts instead get sources that are far away in terms of word counts.
    """
    clusters = root / "clusters"
    labels = np.load(clusters / "assignments.npz")["labels"].astype(np.int64)
    manifest = json.loads((clusters / "manifest.json").read_text())
    with np.load(clusters / "treatment_global.npz") as arrays:
        treatment = {k: arrays[k] for k in ("mu0", "mu1")}
    _, centroids, sizes, _ = compute_cluster_centroids(
        labels, root / "features/bow.npy", n_pca=config["pca_dim"])
    targets = [task["target_cluster"] for task in manifest["tasks"]]
    tasks = choose_sources(targets, sizes, pairwise_distances(centroids),
                           source_min=config["pairing"]["source_min"],
                           source_min_total=config["pairing"]["source_min_total"])
    write_indices(tasks, labels, treatment, root / "benchmark_bow")
