"""The PeerRead benchmark and its reports."""

import json

import numpy as np
import pandas as pd
import pytest

from experiments.datasets import PeerRead
from experiments.peerread.build import build
from experiments.peerread.evidence import extract_empirical_evidence

pytest.importorskip("sklearn")


@pytest.mark.parametrize("abstract, reports_evaluation", [
    ("We propose a parser. Experiments on two datasets show that it is faster.", 1),
    ("We evaluate our method on ImageNet.", 1),
    ("We prove a lower bound on the sample complexity.", 0),
    ("Previous work has been evaluated on benchmarks. We give a proof.", 0),
    ("We will evaluate the approach on real data in future work.", 0)])
def test_empirical_evidence(abstract, reports_evaluation):
    assert extract_empirical_evidence(abstract).E == reports_evaluation


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """A benchmark built from 60 made-up papers."""
    raw = tmp_path_factory.mktemp("raw")
    folder = raw / "data/arxiv.cs.ai_2007-2017/train"
    for name in ("reviews", "parsed_pdfs"):
        (folder / name).mkdir(parents=True)
    for i in range(60):
        paper = {"id": f"1{i:03d}.1000", "title": "Deep nets" if i % 3 else "Logic",
                 "abstract": "We evaluate it on data." if i % 5 else "We prove\nit.",
                 "DATE_OF_SUBMISSION": "3-MAY-2017" if i >= 40 else "3-MAY-2014"}
        parsed = {"metadata": {"authors": ["A B"], "emails": ["a@b.c"], "sections": [
            {"heading": None, "text": "A Theorem here" if i % 4 == 0 else "Theorems"}]}}
        (folder / f"reviews/{paper['id']}.json").write_text(json.dumps(paper))
        (folder / f"parsed_pdfs/{paper['id']}.pdf.json").write_text(json.dumps(parsed))
    root = tmp_path_factory.mktemp("peerread")
    truth = build(raw, root)
    assert truth[1.0] > truth[0.0] > 0
    return root


def test_columns_of_the_papers(root):
    papers = pd.read_csv(root / "papers.csv")
    index = np.arange(60)
    assert papers["T"].tolist() == (index % 4 == 0).astype(int).tolist()
    assert papers["Z"].tolist() == (index % 3 != 0).astype(int).tolist()
    assert papers["E"].tolist() == (index % 5 != 0).astype(int).tolist()


def test_only_the_target_outcomes_shift(root):
    plain, shifted = PeerRead(root, 0), PeerRead(root, 1)
    assert plain.ids == [1, 2, 3, 4, 5]
    changed = 0
    for k in plain.ids:
        a, b = plain.load(k), shifted.load(k)
        assert (len(a.source), len(a.target)) == (40, 20)
        assert np.array_equal(a.source.Y, b.source.Y)
        assert np.array_equal(a.target.X, b.target.X)
        assert (b.target.Y >= a.target.Y).all()     # the same draws, a larger effect
        changed += int((b.target.Y != a.target.Y).sum())
        assert b.ate_true == shifted.truth[k]
    assert changed > 0


def test_text_and_word_counts_are_aligned(root):
    counts, text = PeerRead(root, 0).load(1), PeerRead(root, 0, features="text").load(1)
    assert np.array_equal(counts.target.row_id, text.target.row_id)
    n_words = [len(set(story.lower().replace(":", " ").replace(".", " ").split()))
               for story in text.target.X]
    assert np.count_nonzero(counts.target.X, axis=1).tolist() == n_words
