"""FIDDLE: neural nuisance estimation on a single population, without transfer.

One network (FAST-NN by default) is trained for the propensity and one for the outcomes.
The training population and the population of interest give the baselines of the paper:

==========  ============  ===================================================
``train``   ``evaluate``  Name in the paper
==========  ============  ===================================================
``source``  ``target``    FIDDLE (source-only)
``target``  ``target``    FIDDLE (target-only)
``pooled``  ``target``    FIDDLE trained on source and target rows together
``source``  ``source``    FIDDLE for the source's own ATE
==========  ============  ===================================================
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trace_ate.core import AIPWPolicy, Nuisances, Task
from trace_ate.options import option

from .networks import FASTNN, VanillaNN
from .projections import START_VECTORS, StartVectors, projection_matrix
from .training import TrainConfig, Trainer, as_tensor, penalty_weight, resolve_device


@dataclass(frozen=True)
class FiddleConfig:
    """FIDDLE."""

    train: str = option("target", "training population")
    evaluate: str = option("target", "population whose ATE is estimated")
    arch: str = option("fast", "network family: fast or vanilla")
    depth: int = option(4, "network depth")
    width: int = option(300, "hidden width")
    sparsity: int = option(300, "columns of the sparse projection")
    r_bar: int = option(20, "factor surrogates")
    m: int = option(100, "training rows reserved for the projection")
    center_factors: bool = option(False, "center covariates before the projection")
    factor_start: str = option(
        "fixed", "start vectors of the factor estimation, which set the signs of the factors",
        choices=START_VECTORS)
    epochs: int = option(100, "maximum epochs")
    batch_size: int = option(64, "mini-batch size")
    learning_rate: float = option(1e-4, "learning rate")
    patience: int = option(64, "early-stopping patience, epochs")
    min_delta: float = option(0.0, "smallest improvement that counts")
    tau: float = option(0.005, "truncation level of the l1-type penalty")
    val_ratio: float = option(0.2, "validation share")
    clip: float = option(0.1, "propensities are moved into [clip, 1 - clip], also in training")
    restore_best: bool = option(
        False, "keep the best epoch instead of the last")

    def __post_init__(self) -> None:
        if self.train not in ("source", "target", "pooled"):
            raise ValueError(f"unknown training population {self.train!r}")
        if self.evaluate not in ("source", "target"):
            raise ValueError(f"unknown evaluation population {self.evaluate!r}")
        if self.evaluate == "source" and self.train != "source":
            raise ValueError("the source ATE is estimated from source rows only")


class Fiddle:
    """Factor-informed double deep learning estimator."""

    config_class = FiddleConfig

    def __init__(self, config: FiddleConfig = FiddleConfig(), device: str = "auto"):
        self.config = config
        self.policy = AIPWPolicy(clip=(config.clip, 1 - config.clip))
        self.device = resolve_device(device)
        self._start = StartVectors(config.factor_start)

    def fit(self, task: Task) -> Nuisances:
        """Train on the chosen population and predict the rows of the evaluated one."""
        cfg = self.config
        source, target = task.source, task.target
        if cfg.train == "pooled":
            X = np.concatenate([source.X, target.X])
            T, Y = np.concatenate([source.T, target.T]), np.concatenate([source.Y, target.Y])
        else:
            data = source if cfg.train == "source" else target
            X, T, Y = data.X, data.T, data.Y

        # Set aside m rows to learn the factor projection. Nothing is trained on them.
        keep = np.ones(len(T), dtype=bool)
        keep[np.random.choice(len(T), cfg.m, replace=False)] = False
        X_fit = X[keep]
        T_fit, Y_fit = np.asarray(T[keep]), np.asarray(Y[keep])

        # Predict every row of the evaluated population that was not set aside.
        if cfg.train == cfg.evaluate:
            X_eval, rows = X_fit, np.flatnonzero(keep)
        elif cfg.train == "pooled":
            offset = len(source)
            rows = np.flatnonzero(keep[offset:])
            X_eval = target.X[rows]
        else:
            X_eval, rows = target.X, np.arange(len(target))

        make = self._model_factory(X[~keep])
        propensity, outcome = make(), make()
        penalty = penalty_weight(X_fit)
        info = {"n_reserved": int((~keep).sum()), "val_loss": {}}

        def fit_predict(name, trainer, X_nuisance, y, bounded):
            self._fit(trainer, X_nuisance, y, penalty, bounded)
            info["val_loss"][name] = {cfg.train: trainer.best_val_loss}
            return trainer.predict(X_eval, bounded=bounded).cpu().numpy().ravel()

        pi = fit_predict("pi", propensity, X_fit, T_fit, True)
        # As in the paper, the same model is trained for mu1 and then, from the weights
        # it has reached, for mu0.
        mu1 = fit_predict("mu1", outcome, X_fit[T_fit == 1], Y_fit[T_fit == 1], False)
        mu0 = fit_predict("mu0", outcome, X_fit[T_fit == 0], Y_fit[T_fit == 0], False)
        return Nuisances(pi, mu0, mu1, rows, info)

    def _model_factory(self, X_reserved: np.ndarray):
        """A function that builds a fresh, untrained model for one nuisance."""
        cfg = self.config
        p = X_reserved.shape[1]
        train = TrainConfig(cfg.epochs, cfg.batch_size, cfg.learning_rate, cfg.patience,
                            cfg.min_delta, cfg.tau, "mse", cfg.restore_best)
        if cfg.arch == "vanilla":
            return lambda: Trainer(VanillaNN(p, depth=cfg.depth, width=cfg.width, clip=cfg.clip),
                                   train, self.device)
        center = X_reserved.mean(axis=0) if cfg.center_factors else None
        weights = projection_matrix(
            X_reserved if center is None else X_reserved - center, cfg.r_bar, self._start)
        return lambda: Trainer(
            FASTNN(p, weights, depth=cfg.depth, width=cfg.width, sparsity=cfg.sparsity,
                   center=center, clip=cfg.clip), train, self.device)

    def _fit(self, trainer: Trainer, X, y, penalty: float, bounded: bool) -> None:
        """Split off validation rows and train one model."""
        from sklearn.model_selection import train_test_split

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=self.config.val_ratio)
        tensors = [as_tensor(a, self.device) for a in (X_train, y_train, X_val, y_val)]
        X_train, y_train, X_val, y_val = tensors
        trainer.fit(X_train, y_train[:, None], X_val, y_val[:, None],
                    penalty=penalty, bounded=bounded)
