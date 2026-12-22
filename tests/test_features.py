import numpy as np
import pytest

from experiments.hidden_states.extract import HiddenStateOptions, extract
from experiments.hidden_states.pooling import late_chunk_pool, mean_pool, prompt_eol, standardize


def test_prompt_eol_template():
    assert prompt_eol(' He said "no"?') == "This sentence : \"He said 'no'.\" means in one word:\""
    assert prompt_eol("Fine") == 'This sentence : "Fine." means in one word:"'


def test_pooling_ignores_special_tokens():
    states = np.array([[100., 100.], [1., 0.], [3., 0.], [5., 2.]], dtype=np.float32)
    offsets = [(0, 0), (0, 2), (2, 4), (4, 6)]
    assert mean_pool(states, offsets) == pytest.approx([3, 2 / 3])
    assert late_chunk_pool(states, offsets, [(0, 4), (4, 6)], max_chunks=3) == pytest.approx(
        [2, 0, 5, 2, 0, 0])


def test_standardize_is_accurate_far_from_zero(tmp_path):
    X = np.random.default_rng(0).normal(size=(500, 3)).astype(np.float32)
    X[:, 1] += 4000
    X[:, 2] = 7
    np.save(tmp_path / "x.npy", X)
    standardize(tmp_path / "x.npy", tmp_path / "z.npy", block_rows=64)
    mean, std = X.mean(0, dtype=float), X.std(0, dtype=float)
    expected = (X - mean) / np.where(std > 0, std, 1)       # a constant column stays at 0
    assert np.allclose(np.load(tmp_path / "z.npy"), expected, atol=1e-3)


def test_extraction_is_aligned_and_resumable(demo, tmp_path, monkeypatch):
    monkeypatch.setattr("experiments.hidden_states.extract.PART_ROWS", 100)
    calls = []

    def token_states(texts):
        calls.append(len(texts))
        if len(calls) == 3:
            raise RuntimeError("interrupted")
        return [(np.array([[len(t), 1.0]], dtype=np.float32), [(0, len(t))]) for t in texts]

    root = tmp_path / "bench"
    (root / "features").mkdir(parents=True)
    (root / "posts.csv").write_bytes((demo / "posts.csv").read_bytes())
    options = HiddenStateOptions(name="toy", pooling="mean")
    with pytest.raises(RuntimeError):
        extract(options, root, token_states=token_states)
    extract(options, root, token_states=token_states)
    X = np.load(root / "features/toy.npy")
    assert len(X) == 440 and calls == [100, 100, 100, 100, 100, 40]
    assert not (root / "features/toy.parts").exists()
