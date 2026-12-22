"""Chooses source and target populations, and draws the treatment.

A target is one topic group of moderate size. Its source is made of the groups that are
farthest from it. The treatment is drawn once for all posts, with a probability that depends
on the text and on the topic group.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

CLUSTER_CONSTANT_RANGE = 0.75
PROPENSITY_CLIP = (0.05, 0.95)
CAL_MEAN_RANGE = (0.15, 0.85)
CAL_MAX_CLIP_FRACTION = 0.05
CAL_MAX_RETRIES = 5


def verdict_to_binary(verdict):
    """1 if the author is judged at fault (YTA, ESH), 0 if not (NTA, NAH).

    The raw file uses the codes 0 NTA, 1 YTA, 2 ESH and 3 NAH.
    """
    verdict_arr = np.asarray(verdict).astype(int)
    return np.where(np.isin(verdict_arr, [0, 3]), 0, 1).astype(np.int64)


def pairwise_distances(centroids: np.ndarray) -> np.ndarray:
    """Euclidean distance between every two group centers."""
    diff = centroids[:, None, :] - centroids[None, :, :]
    return np.linalg.norm(diff, axis=-1).astype(np.float32)


def farthest_point_sample(candidates, D, m, seed):
    """Choose ``m`` groups that lie far apart.

    The first is random. Each further one is the group farthest from all chosen so far.
    """
    pool = list(candidates)
    if len(pool) < m:
        raise ValueError(f"farthest_point_sample: pool size {len(pool)} < m={m}")
    rng = np.random.default_rng(seed)
    picked = [int(rng.choice(pool))]
    remaining = [c for c in pool if c != picked[0]]
    while len(picked) < m:
        dists = np.array([min(D[c, p] for p in picked) for c in remaining])
        idx = int(np.argmax(dists))
        picked.append(remaining.pop(idx))
    return picked


def build_source_group(target: int, candidates, sizes, D, *,
                       min_total: int) -> list[int] | None:
    """Add groups, farthest from ``target`` first, until they contain ``min_total`` posts."""
    ranked = sorted((c for c in candidates if c != target), key=lambda c: -float(D[target, c]))
    group, total = [], 0
    for c in ranked:
        group.append(int(c))
        total += int(sizes[c])
        if total >= min_total:
            return group
    return None


def choose_sources(targets, sizes, D, *, source_min: int, source_min_total: int) -> list[dict]:
    """Give every target its source groups; ``D`` holds the distances between groups."""
    candidates = [k for k in range(len(sizes)) if int(sizes[k]) >= source_min]
    tasks = []
    for q in targets:
        group = build_source_group(q, candidates, sizes, D, min_total=source_min_total)
        if group is None:
            raise RuntimeError(f"target cluster {q} has no source group with "
                               f"{source_min_total} posts")
        tasks.append({"task_id": len(tasks) + 1, "target_cluster": int(q),
                      "source_clusters": group})
    return tasks


def draw_propensity_params(z_dim, n_clusters, eig, seed,
                           cluster_constant_range=CLUSTER_CONSTANT_RANGE):
    """Draw the coefficients of the propensity: a weight per text dimension, a constant per group.

    The weights are scaled so that the text and the groups matter to a similar degree.
    """
    rng = np.random.default_rng(seed)
    s = float(np.sqrt(np.mean(eig)))
    if s <= 0:
        raise RuntimeError("Non-positive spectral scale; check eigenvalues")
    w_half_width = 0.5 / (s * np.sqrt(z_dim))
    w = rng.uniform(-w_half_width, w_half_width, size=z_dim).astype(np.float64)
    c = rng.uniform(-cluster_constant_range, cluster_constant_range,
                    size=n_clusters).astype(np.float64)
    return w, c


def compute_propensity(Z, labels, w, c, clip_low, clip_high):
    """Probability of treatment of every post, kept within the given limits."""
    logits = Z @ w + c[labels]
    pi = 1.0 / (1.0 + np.exp(-logits))
    return np.clip(pi, clip_low, clip_high)


def _calibration_check(pi, labels, K):
    """Check that no group is treated almost always or almost never."""
    per_cluster_mean = np.zeros(K)
    per_cluster_clipped = np.zeros(K)
    for k in range(K):
        mask = labels == k
        if not mask.any():
            continue
        vals = pi[mask]
        per_cluster_mean[k] = float(vals.mean())
        clipped = (np.isclose(vals, PROPENSITY_CLIP[0])
                   | np.isclose(vals, PROPENSITY_CLIP[1]))
        per_cluster_clipped[k] = float(clipped.mean())
    mean_ok = ((per_cluster_mean >= CAL_MEAN_RANGE[0])
               & (per_cluster_mean <= CAL_MEAN_RANGE[1]))
    return {
        "mean_ok_frac": float(mean_ok.mean()),
        "mean_ok_passed": float(mean_ok.mean()) >= 0.95,
        "max_clipped_fraction": float(per_cluster_clipped.max()),
        "clipped_ok_passed": bool((per_cluster_clipped <= CAL_MAX_CLIP_FRACTION).all()),
    }


def calibrate_propensity(Z, labels, K, eig, cluster_seed):
    """Draw coefficients until the check passes, halving them and changing the seed each time.

    After ``CAL_MAX_RETRIES`` failed retries, the last draw is kept and marked as failed.
    """
    last = None
    shrink = 1.0
    for attempt in range(CAL_MAX_RETRIES + 1):
        w, c = draw_propensity_params(Z.shape[1], K, eig, cluster_seed + attempt)
        w = w * shrink
        c = c * shrink
        pi = compute_propensity(Z, labels, w, c, *PROPENSITY_CLIP)
        info = _calibration_check(pi, labels, K)
        last = (w, c, pi, info, shrink, cluster_seed + attempt)
        if info["mean_ok_passed"] and info["clipped_ok_passed"]:
            return w, c, pi, {
                "retries": attempt,
                "passed": True,
                "mean_ok_frac": info["mean_ok_frac"],
                "max_clipped_fraction": info["max_clipped_fraction"],
                "shrink": shrink,
                "final_draw_seed": cluster_seed + attempt,
            }
        shrink *= 0.5
    w, c, pi, info, shrink, seed = last
    return w, c, pi, {
        "retries": CAL_MAX_RETRIES,
        "passed": False,
        "mean_ok_frac": info["mean_ok_frac"],
        "max_clipped_fraction": info["max_clipped_fraction"],
        "shrink": shrink * 2,  # undo the last halving, which was not used
        "final_draw_seed": seed,
    }


def materialize_global_treatment(pi, metadata, seed):
    """Draw the treatment, and with it the observed outcome, of every post."""
    rng = np.random.default_rng(seed)
    T = (rng.random(len(pi)) < pi).astype(np.int64)
    mu0 = verdict_to_binary(metadata["rand_verdict"].to_numpy())
    mu1 = verdict_to_binary(metadata["top_verdict"].to_numpy())
    Y = np.where(T == 1, mu1, mu0).astype(np.int64)
    tau_true = (mu1 - mu0).astype(np.int64)
    return T, Y, mu0, mu1, tau_true


def compute_cluster_centroids(
    labels: np.ndarray,
    embeddings_path: Path,
    *,
    n_pca: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reduce the embeddings with PCA and average them within each group."""
    from sklearn.decomposition import PCA

    embeddings_path = Path(embeddings_path)
    log.info(f"loading {embeddings_path} ...")
    X = np.load(embeddings_path).astype(np.float32, copy=False)
    log.info(f"X shape={X.shape}, fitting PCA(n_components={n_pca}) ...")
    pca = PCA(n_components=n_pca, random_state=0)
    Z = pca.fit_transform(X).astype(np.float32)
    eig = pca.explained_variance_.astype(np.float64)
    del X

    K = int(labels.max()) + 1
    centroids = np.zeros((K, n_pca), dtype=np.float32)
    sizes = np.zeros(K, dtype=np.int64)
    for k in range(K):
        mask = labels == k
        sizes[k] = int(mask.sum())
        if sizes[k] > 0:
            centroids[k] = Z[mask].mean(axis=0)
    log.info(f"K={K}, Z shape={Z.shape}, centroids shape={centroids.shape}")
    return Z, centroids, sizes, eig


def assemble_tasks(centroids: np.ndarray, sizes: np.ndarray, *, target_min: int,
                   target_max: int, source_min: int, source_min_total: int,
                   n_tasks: int, seed: int) -> tuple[dict, np.ndarray]:
    """Choose the targets and give each one its source."""
    D = pairwise_distances(centroids)
    targets = [k for k in range(len(sizes)) if target_min <= int(sizes[k]) <= target_max]
    if not targets:
        raise RuntimeError(f"no cluster has between {target_min} and {target_max} posts")
    if len(targets) < n_tasks:
        log.warning("only %d eligible target clusters for %d requested tasks",
                    len(targets), n_tasks)
        n_tasks = len(targets)

    tasks = choose_sources(farthest_point_sample(targets, D, m=n_tasks, seed=seed), sizes, D,
                           source_min=source_min, source_min_total=source_min_total)
    manifest = {
        "n_clusters": len(sizes),
        "cluster_sizes": [int(s) for s in sizes],
        "target_size_range": [target_min, target_max],
        "source_min_size": source_min,
        "source_group_min_total": source_min_total,
        "seed": seed,
        "tasks": tasks,
    }
    return manifest, D


def materialize_treatment(
    Z: np.ndarray,
    labels: np.ndarray,
    K: int,
    eig: np.ndarray,
    metadata: pd.DataFrame,
    *,
    cluster_seed: int,
    treatment_seed: int,
) -> tuple[dict, dict, dict]:
    """Calibrate the propensity, then draw treatment and outcome for all posts."""
    log.info(f"calibrating propensity over Z={Z.shape}, K={K}")
    w, c, pi, calib = calibrate_propensity(
        Z, labels, K, eig, cluster_seed=cluster_seed,
    )
    log.info(f"calibration: passed={calib['passed']}, retries={calib['retries']}, "
             f"mean_ok_frac={calib['mean_ok_frac']:.3f}, "
             f"max_clipped={calib['max_clipped_fraction']:.3f}, shrink={calib['shrink']}")

    T, Y, mu0, mu1, tau_true = materialize_global_treatment(
        pi, metadata, seed=treatment_seed,
    )
    treatment = {
        "T": T,
        "Y": Y,
        "pi": pi.astype(np.float64),
        "mu0": mu0,
        "mu1": mu1,
        "tau_true": tau_true,
    }
    propensity = {
        "propensity_weights": w.astype(np.float64),
        "cluster_constants": c.astype(np.float64),
        "clip_low": np.float64(PROPENSITY_CLIP[0]),
        "clip_high": np.float64(PROPENSITY_CLIP[1]),
        "final_draw_seed": np.int64(calib["final_draw_seed"]),
    }
    return treatment, propensity, calib
