import json

import numpy as np
import pandas as pd
import pytest

from experiments.tracebench.clustering import assign_post_topics
from experiments.tracebench.materialize import aligned_stories, encode_bow
from experiments.tracebench.task_generation import assemble_tasks, verdict_to_binary


def test_fault_verdicts_are_the_positive_outcome():
    # Codes of the raw file: 0 NTA, 1 YTA, 2 ESH, 3 NAH.
    assert verdict_to_binary([0, 1, 2, 3]).tolist() == [0, 1, 1, 0]


def test_targets_are_distinct_and_absent_from_their_own_source():
    rng = np.random.default_rng(0)
    sizes = np.concatenate([rng.integers(250, 500, 8), rng.integers(100, 900, 30)])
    manifest, _ = assemble_tasks(rng.normal(size=(38, 5)), sizes, target_min=250,
                                 target_max=500, source_min=10, source_min_total=2000,
                                 n_tasks=5, seed=0)
    targets = [t["target_cluster"] for t in manifest["tasks"]]
    assert len(targets) == len(set(targets)) == 5
    for task in manifest["tasks"]:
        assert task["target_cluster"] not in task["source_clusters"]
        assert sizes[task["source_clusters"]].sum() >= 2000


def test_topic_labels_resume(tmp_path):
    class Backend:
        def __init__(self):
            self.seen = 0

        def run_batch(self, prompts, **_):
            self.seen += len(prompts)
            return ['{"topic": "Family Holiday-Invite"}', "not json"][:len(prompts)]

    cache = tmp_path / "topics.json"
    cache.write_text(json.dumps({"0": "done"}))
    backend = Backend()
    assert assign_post_topics(["a", "b", "c"], backend, cache) == [
        "done", "family_holiday_invite", "unparsed"]
    assert backend.seen == 2
    assert set(json.loads(cache.read_text())) == {"0", "1", "2"}


def test_bow_rows_follow_the_posts(tmp_path):
    pytest.importorskip("sklearn")
    pd.DataFrame({"post": ["a", "b"], "story": ["cat dog", "dog dog"]}).to_csv(
        tmp_path / "raw.csv", index=False)
    stories = aligned_stories(tmp_path / "raw.csv", pd.DataFrame({"post": ["b", "a"]}))
    assert stories == ["dog dog", "cat dog"]
    encode_bow(stories, tmp_path)
    vocabulary = json.loads((tmp_path / "features/bow_vocabulary.json").read_text())
    assert vocabulary == ["cat", "dog"]
    assert np.load(tmp_path / "features/bow.npy").tolist() == [[0, 2], [1, 1]]
