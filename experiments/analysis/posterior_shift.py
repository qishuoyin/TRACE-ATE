"""Do treatment and outcomes in the target follow the source's model?

Models of ``T``, ``Y(0)`` and ``Y(1)`` are trained on the 128 principal components of the
story embeddings. If the target differs from the source only in these covariates, a model
trained on the source is also right on the target. Two checks look for more than that:

* **by task**: how far must the logit of the source model be moved to fit the target? For
  comparison, the same number is computed for 300 posts held out from the source;
* **by topic**: do errors on topics that a model has not seen vary more than random error
  would? For comparison, topics are replaced by random groups of the same sizes.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = {"T": "Treatment", "mu0": "Y(0)", "mu1": "Y(1)"}
N_HELD_OUT = 300


def _models(seed: int, strength: float) -> dict[str, Callable]:
    """Constructors of the two kinds of models."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression

    return {"Logistic regression": lambda: LogisticRegression(C=strength, max_iter=3000),
            "Gradient boosting": lambda: HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, l2_regularization=1.0, early_stopping=True,
                random_state=seed)}


def intercept_correction(y: np.ndarray, p: np.ndarray) -> float:
    """The number to add to ``logit(p)`` so that the average prediction matches ``y``."""
    from scipy.optimize import brentq
    from scipy.special import expit, logit

    offset = logit(np.clip(p, 1e-6, 1 - 1e-6))
    return brentq(lambda a: np.sum(y - expit(offset + a)), -10, 10)


def calibration_z(y: np.ndarray, p: np.ndarray) -> float:
    """Observed minus predicted count, in standard errors."""
    return float((y.sum() - p.sum()) / np.sqrt(np.sum(p * (1 - p))))


def dispersion(y: np.ndarray, p: np.ndarray, groups: np.ndarray) -> float:
    """Squared error of each group's count over its variance, averaged; about 1 if ``p`` fits."""
    sums = pd.DataFrame({"error": y - p, "variance": p * (1 - p)}).groupby(groups).sum()
    return float(np.mean(sums["error"] ** 2 / sums["variance"]))


def _penalty(X: np.ndarray, y: np.ndarray) -> float:
    """The inverse penalty ``C`` that 3-fold cross-validation picks, by accuracy."""
    from sklearn.linear_model import LogisticRegressionCV

    fit = LogisticRegressionCV(Cs=[1e-3, 1e-2, 1e-1, 1], cv=3, scoring="accuracy",
                               max_iter=3000).fit(X, y)
    return float(np.ravel(fit.C_)[0])


def posterior_shift(root: Path | str, groups: str = "benchmark", seed: int = 2026
                    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both checks for TRACE-Bench, as ``(by task, by topic)``."""
    # scikit-learn 1.10 renames C, Cs and C_ and warns about each use; the models are the same.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
        return _posterior_shift(root, groups, seed)


def _posterior_shift(root: Path | str, groups: str, seed: int
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.preprocessing import StandardScaler

    root, rng = Path(root), np.random.default_rng(seed)
    Z = StandardScaler().fit_transform(np.load(root / "clusters/pca_scores.npy"))
    topics = np.load(root / "clusters/assignments.npz")["labels"]
    with np.load(root / "clusters/treatment_global.npz") as arrays:
        labels = {name: arrays[name].astype(int) for name in LABELS}
    offsets = np.load(root / "clusters/propensity_global.npz")["cluster_constants"]

    # The penalty is chosen once for each label, on a subset of the posts.
    subset = rng.choice(len(Z), min(20_000, len(Z)), replace=False)
    models = {name: _models(seed, _penalty(Z[subset], y[subset])) for name, y in labels.items()}
    random_groups = rng.permutation(topics)
    by_topic = [{"Label": LABELS[name], "Model": kind,
                 "By topic": dispersion(y, _unseen_groups(model, Z, y, topics), topics),
                 "Random groups": dispersion(y, _unseen_groups(model, Z, y, random_groups),
                                             random_groups)}
                for name, y in labels.items() for kind, model in models[name].items()]

    rows, folder = [], root / groups
    tasks = sorted(int(path.stem.split("_")[-1]) for path in
                   folder.glob("indices_target_sim_*.npy"))
    for task in tasks:
        source, target = (np.load(folder / f"indices_{d}_sim_{task}.npy")
                          for d in ("source", "target"))
        held_out = rng.choice(len(source), min(N_HELD_OUT, len(source) // 4), replace=False)
        train = np.delete(source, held_out)
        designed = offsets[topics[target[0]]] - offsets[topics[source]].mean()
        for name, y in labels.items():
            for kind, model in models[name].items():
                fitted = model().fit(Z[train], y[train])
                for where, posts in (("target", target), ("held-out source", source[held_out])):
                    p = fitted.predict_proba(Z[posts])[:, 1]
                    rows.append({"task": task, "label": name, "model": kind, "posts": where,
                                 "correction": intercept_correction(y[posts], p),
                                 "z": calibration_z(y[posts], p), "designed": designed})
    return _summarize(pd.DataFrame(rows)), pd.DataFrame(by_topic)


def _unseen_groups(model: Callable, Z: np.ndarray, y: np.ndarray, groups: np.ndarray
                   ) -> np.ndarray:
    """Predictions for every group by a model that has not seen the group."""
    from sklearn.model_selection import GroupKFold

    p = np.empty(len(y))
    for train, test in GroupKFold(n_splits=min(10, len(np.unique(groups)))).split(Z, y, groups):
        p[test] = model().fit(Z[train], y[train]).predict_proba(Z[test])[:, 1]
    return p


def _summarize(frame: pd.DataFrame) -> pd.DataFrame:
    """One row for each label and model."""
    rows = []
    for (label, model), part in frame.groupby(["label", "model"], sort=False):
        row = {"Label": LABELS[label], "Model": model}
        for where, name in (("target", "target"), ("held-out source", "source")):
            some = part[part["posts"] == where]
            row[f"Correction, {name}"] = some["correction"].abs().mean()
            row[f"Miscalibrated, {name}"] = f"{(some['z'].abs() > 2).sum()}/{len(some)}"
        some = part[part["posts"] == "target"]
        row["Correlation with design"] = (some["correction"].corr(some["designed"])
                                          if label == "T" else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)
