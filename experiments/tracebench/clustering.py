"""Topics: an LLM labels each post, and BERTopic groups the labels."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from trace_ate.core.io import atomic_write_json

log = logging.getLogger(__name__)

LABEL_BATCH = 512               # posts per batch

_SNAKE_CASE_BAD_CHARS = re.compile(r"[^a-z0-9_]+")
_MULTI_UNDERSCORE = re.compile(r"_+")

SYSTEM_PROMPT_LABELING = """\
Consider this AITA (r/AmItheAsshole) post. Label this post with the situational
topic of the conflict. The label should be usable as a Python dict key:
  - lower case letters and underscores only
  - 2 to 4 words joined by underscore
  - describes the SITUATION (who is involved, what kind of conflict),
    NOT stylistic features (length, tone, age of poster, narration style)

Examples of good labels:
  family_holiday_invite, roommate_chores_dispute, wedding_guest_etiquette,
  workplace_coworker_lunch, stranger_grocery_line, child_discipline_partner,
  pet_household_responsibility, money_loan_friend, neighbor_noise_complaint.

Output STRICT JSON with exactly these two keys, no prose, no preamble:
  {"topic": "<snake_case_topic>", "reason": "<one short sentence>"}
"""

USER_PROMPT_LABELING = """\
Story:
{story}

Return JSON only.
"""


def _to_snake_case(s: str) -> str:
    """Lower case, with underscores between words."""
    s = s.strip().lower().replace("-", "_").replace(" ", "_")
    s = _SNAKE_CASE_BAD_CHARS.sub("", s)
    return _MULTI_UNDERSCORE.sub("_", s).strip("_")


def _safe_parse_json(text: str | None) -> dict | None:
    """Read the JSON object in a reply, or return None."""
    if text is None:
        return None
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n", "", text)
        text = re.sub(r"\n```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        first = text.find("{")
        last = text.rfind("}")
        if first >= 0 and last > first:
            try:
                return json.loads(text[first : last + 1])
            except json.JSONDecodeError:
                return None
        return None


def assign_post_topics(
    stories: Sequence[str],
    backend,
    cache_path: Path,
    *,
    label_max_tokens: int = 2048,
) -> list[str]:
    """Ask the LLM for the topic of every story that has none yet.

    The labels are saved in ``cache_path`` after every batch.
    """
    cache_path = Path(cache_path)
    cache: dict[str, str] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    n = len(stories)
    todo = [i for i in range(n) if str(i) not in cache]
    log.info("%d of %d stories still need a topic", len(todo), n)
    for start in range(0, len(todo), LABEL_BATCH):
        batch = todo[start:start + LABEL_BATCH]
        prompts = [(SYSTEM_PROMPT_LABELING, USER_PROMPT_LABELING.format(story=stories[i]))
                   for i in batch]
        # No sampling settings are given, so the model always picks the likeliest token.
        replies = backend.run_batch(prompts, max_tokens=label_max_tokens, json_mode=True)
        for i, reply in zip(batch, replies, strict=True):
            obj = _safe_parse_json(reply)
            topic = _to_snake_case(str(obj["topic"])) if obj and "topic" in obj else ""
            cache[str(i)] = topic or "unparsed"
        atomic_write_json(cache_path, cache, indent=None)
        log.info("topics: %d/%d", min(start + LABEL_BATCH, len(todo)), len(todo))

    labels = [cache[str(i)] for i in range(n)]
    log.info("%d topics, %d unparsed", n, labels.count("unparsed"))
    return labels


def cluster_topic_strings_bertopic(
    topic_strings: Sequence[str],
    cache_path: Path,
    *,
    embedding_model_name: str = "all-MiniLM-L6-v2",
    umap_n_neighbors: int = 30,
    umap_n_components: int = 5,
    umap_min_dist: float = 0.0,
    hdbscan_min_cluster_size: int = 50,
    hdbscan_min_samples: int = 5,
    vectorizer_min_df: int = 1,
    vectorizer_ngram_range: tuple[int, int] = (1, 2),
    reduce_outliers: bool = False,
    reduce_outlier_threshold: float = 0.5,
    target_size: tuple[int, int] = (250, 750),
    seed: int = 2026,
) -> tuple[np.ndarray, list[str]]:
    """Group the topics. Returns the group of each post and the group names.

    The result is saved in ``cache_path`` and reused if the settings are the same.
    ``target_size`` only decides which group sizes the log reports as out of range.
    """
    cache_path = Path(cache_path)
    config_now = {
        "embedding_model": str(embedding_model_name),
        "umap": {
            "n_neighbors": int(umap_n_neighbors),
            "n_components": int(umap_n_components),
            "min_dist": float(umap_min_dist),
            "metric": "cosine",
        },
        "hdbscan": {
            "min_cluster_size": int(hdbscan_min_cluster_size),
            "min_samples": int(hdbscan_min_samples),
            "metric": "euclidean",
            "cluster_selection_method": "eom",
        },
        "vectorizer": {
            "min_df": int(vectorizer_min_df),
            "ngram_range": list(vectorizer_ngram_range),
            "stop_words": "english",
        },
        "reduce_outliers": bool(reduce_outliers),
        "reduce_outliers_threshold": float(reduce_outlier_threshold),
        "seed": int(seed),
        "preprocess": "underscore_to_space",
    }

    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text())
            if (cached.get("method") == "bertopic"
                    and cached.get("config") == config_now):
                labels_int = np.asarray(cached["labels"], dtype=np.int64)
                cluster_names = list(cached["cluster_names"])
                log.info(f"cache hit ({cache_path}); K={len(cluster_names)}, "
                         f"raw_outliers={cached.get('n_outliers_raw', '?')}, "
                         f"reassigned={cached.get('n_outliers_reassigned', '?')}, "
                         f"orphaned={cached.get('n_outliers_orphaned', '?')}")
                return labels_int, cluster_names
            log.info("cache config mismatch — recomputing")
        except Exception as e:
            log.info(f"cache read failed ({e}); recomputing")

    # Imported here, because a saved result can be used without these packages.
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    n = len(topic_strings)
    docs = [str(s).replace("_", " ") for s in topic_strings]
    log.info(f"{n} topic strings (underscores → spaces), "
             f"embedding with {embedding_model_name} ...")
    st_model = SentenceTransformer(embedding_model_name)
    embeddings = st_model.encode(
        docs,
        batch_size=128,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32, copy=False)

    log.info(f"embeddings shape={embeddings.shape}; fitting "
             f"UMAP(n_neighbors={umap_n_neighbors}, n_components={umap_n_components}) + "
             f"HDBSCAN(min_cluster_size={hdbscan_min_cluster_size}) ...")
    umap_model = UMAP(
        n_neighbors=umap_n_neighbors,
        n_components=umap_n_components,
        min_dist=umap_min_dist,
        metric="cosine",
        random_state=seed,
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=hdbscan_min_cluster_size,
        min_samples=hdbscan_min_samples,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )
    vectorizer_model = CountVectorizer(
        stop_words="english",
        min_df=vectorizer_min_df,
        ngram_range=tuple(vectorizer_ngram_range),
    )

    topic_model = BERTopic(
        embedding_model=st_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        language="english",
        calculate_probabilities=False,
        verbose=True,
    )
    topics, _ = topic_model.fit_transform(docs, embeddings)

    n_outliers_raw = int(sum(int(t) == -1 for t in topics))
    log.info(f"HDBSCAN done: {n_outliers_raw} outliers (-1) of {n}")

    if reduce_outliers:
        log.info(f"reduce_outliers (c-tf-idf, threshold={reduce_outlier_threshold}) ...")
        new_topics = topic_model.reduce_outliers(
            docs, topics,
            strategy="c-tf-idf",
            threshold=reduce_outlier_threshold,
        )
        topic_model.update_topics(
            docs, topics=new_topics,
            vectorizer_model=vectorizer_model,
        )
        n_outliers_after = int(sum(int(t) == -1 for t in new_topics))
        n_outliers_reassigned = n_outliers_raw - n_outliers_after
    else:
        new_topics = list(topics)
        n_outliers_reassigned = 0

    info = topic_model.get_topic_info()
    pos_topics = sorted(
        int(t) for t in info["Topic"].tolist() if int(t) >= 0
    )
    remap: dict[int, int] = {tid: i for i, tid in enumerate(pos_topics)}
    cluster_names: list[str] = []
    for tid in pos_topics:
        row = info.loc[info["Topic"] == tid].iloc[0]
        raw_name = str(row.get("Name", f"cluster_{tid}"))
        name = _to_snake_case(raw_name) or f"cluster_{tid}"
        cluster_names.append(name)

    n_outliers_orphaned = int(sum(int(t) == -1 for t in new_topics))
    if n_outliers_orphaned > 0:
        orphan_idx = len(cluster_names)
        cluster_names.append("orphan")
        labels_int = np.array(
            [orphan_idx if int(t) == -1 else remap[int(t)]
             for t in new_topics],
            dtype=np.int64,
        )
    else:
        labels_int = np.array(
            [remap[int(t)] for t in new_topics],
            dtype=np.int64,
        )

    K = len(cluster_names)
    sizes = np.bincount(labels_int, minlength=K)
    too_big = int((sizes > target_size[1]).sum())
    too_small = int((sizes < target_size[0]).sum())
    log.info(f"K={K}, sizes min={int(sizes.min())}, max={int(sizes.max())}, "
             f"mean={float(sizes.mean()):.1f}, "
             f"out-of-band: {too_big}>{target_size[1]}, {too_small}<{target_size[0]}")
    log.info(f"outliers: raw={n_outliers_raw}, reassigned={n_outliers_reassigned}, "
             f"orphaned={n_outliers_orphaned}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({
        "method": "bertopic",
        "labels": labels_int.tolist(),
        "cluster_names": cluster_names,
        "config": config_now,
        "n_outliers_raw": n_outliers_raw,
        "n_outliers_reassigned": int(n_outliers_reassigned),
        "n_outliers_orphaned": n_outliers_orphaned,
    }, indent=2))

    return labels_int, cluster_names
