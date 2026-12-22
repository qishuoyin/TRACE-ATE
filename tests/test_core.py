import json

import numpy as np
import pytest

from trace_ate.core import aipw, difference_in_means, ipw, outcome_regression
from trace_ate.core.io import atomic_write_json

rng = np.random.default_rng(0)


def draw(n=20_000):
    x = rng.normal(size=n)
    pi = 1 / (1 + np.exp(-x))
    t = (rng.random(n) < pi).astype(float)
    y = 2 * t + 3 * x + rng.normal(size=n)
    return x, pi, t, y


def test_aipw_matches_the_formula():
    pi, mu0, mu1 = np.array([.5, .25]), np.array([.2, .4]), np.array([.6, .5])
    t, y = np.array([1, 0]), np.array([1, 0])
    psi = np.array([.4 + (1 - .6) / .5, .1 - (0 - .4) / .75])
    result = aipw(pi, mu0, mu1, t, y)
    assert result["ate"] == pytest.approx(psi.mean())
    assert result["se"] == pytest.approx(psi.std(ddof=1) / np.sqrt(2))


def test_aipw_is_doubly_robust():
    x, pi, t, y = draw()
    good_outcomes = aipw(np.full_like(pi, .5), 3 * x, 3 * x + 2, t, y, clip=None)["ate"]
    good_propensity = aipw(pi, np.zeros_like(x), np.zeros_like(x), t, y, clip=(.01, .99))["ate"]
    assert good_outcomes == pytest.approx(2, abs=.05)
    assert good_propensity == pytest.approx(2, abs=.35)
    assert abs(difference_in_means(t, y) - 2) > 1      # confounded


def test_clipping_keeps_rows_and_trimming_drops_them():
    pi = np.array([.02, .5, .98, .5])
    args = (np.zeros(4), np.ones(4), np.array([0, 1, 1, 0]), np.array([0, 1, 1, 0]))
    clipped = aipw(pi, *args, clip=(.1, .9))
    trimmed = aipw(pi, *args, clip=None, trim=.05)
    assert (clipped["n"], clipped["n_clipped_low"], clipped["n_clipped_high"]) == (4, 1, 1)
    assert (trimmed["n"], trimmed["n_trimmed"]) == (2, 2)


def test_other_estimators():
    pi, t, y = np.array([.5, .5]), np.array([1, 0]), np.array([1., 0.])
    assert ipw(pi, t, y) == pytest.approx(1)
    assert ipw(pi, t, y, normalize=True) == pytest.approx(1)
    assert outcome_regression([0, .2], [.5, .3]) == pytest.approx(.3)


def test_atomic_write_leaves_the_old_file_on_failure(tmp_path):
    path = tmp_path / "a.json"
    atomic_write_json(path, {"ok": 1})
    with pytest.raises(ValueError):
        atomic_write_json(path, {"bad": float("nan")})
    assert json.loads(path.read_text()) == {"ok": 1}
    assert list(tmp_path.iterdir()) == [path]
