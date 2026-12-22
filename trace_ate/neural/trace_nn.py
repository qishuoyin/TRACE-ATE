"""TRACE-NN: transfer learning of the nuisances with neural networks.

For each nuisance (the propensity, and the outcome under each treatment):

1. **Source learning.** Train a network ``g`` on the source.
2. **Shift diagnosis.** Compare the source and target covariances on a few reserved rows.
   If they are close, the target network may use factors estimated from both.
3. **Target adaptation.** Train a smaller network on the target. Its inputs are the
   covariates and the source prediction ``s_hat = g(x)``, so it can correct the source.

``arch`` selects the model used in steps 1 and 3: ``"fast"`` is TRACE-NN, ``"vanilla"`` the
Finetune Vanilla-NN baseline and ``"lasso"`` the Finetune LASSO baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from trace_ate.core import AIPWPolicy, Nuisances, Task
from trace_ate.options import option

from .lasso import LassoTrainer
from .networks import FASTNN, VanillaNN
from .projections import (
    START_VECTORS,
    ProjectionGate,
    StartVectors,
    gated_projection,
    projection_matrix,
)
from .training import (
    TrainConfig,
    Trainer,
    as_tensor,
    penalty_weight,
    random_order,
    resolve_device,
    split_train_val,
)

ARCHITECTURES = ("fast", "vanilla", "lasso")


@dataclass(frozen=True)
class TraceNNConfig:
    """TRACE-NN, and the two Finetune baselines."""

    arch: str = option("fast", "network family: fast, vanilla or lasso")
    # Networks
    depth: int = option(4, "network depth")
    width: int = option(300, "hidden width")
    target_width: int | None = option(None, "hidden width of the target stage (default: half)")
    sparsity: int = option(300, "columns of the sparse projection")
    target_sparsity: int = option(150, "the same for the target stage")
    # Factor projection and shift diagnosis
    r_bar: int = option(20, "factor surrogates")
    m_source: int = option(100, "source rows reserved for the projection")
    m_target: int = option(25, "target rows reserved for the projection")
    delta: float = option(1.0, "shift threshold of the covariance gate (delta_x)")
    center_factors: bool = option(False, "center covariates before the projection")
    # Optimization
    epochs: int = option(100, "maximum epochs")
    batch_size: int = option(64, "mini-batch size")
    learning_rate: float = option(1e-4, "learning rate")
    target_learning_rate: float | None = option(
        None, "learning rate of the target stage (default: the same)")
    patience: int = option(64, "early-stopping patience, epochs")
    min_delta: float = option(0.0, "smallest improvement that counts")
    tau: float = option(0.005, "truncation level of the l1-type penalty")
    val_ratio: float = option(0.2, "validation share")
    clip: float = option(0.1, "propensities are moved into [clip, 1 - clip], also in training")
    propensity_loss: str = option("mse", "mse, or bce")
    outcome_loss: str = option("mse", "mse, or bce")
    restore_best: bool = option(
        False, "keep the best epoch instead of the last")
    factor_start: str = option(
        "fixed", "start vectors of the factor estimation, which set the signs of the factors",
        choices=START_VECTORS)
    row_generator: str = option(
        "numpy", "random numbers that choose the reserved and the validation rows",
        choices=("numpy", "torch"))
    # Finetune LASSO
    lasso_alpha: float = option(0.01, "penalty of the LASSO correction")

    def __post_init__(self) -> None:
        if self.arch not in ARCHITECTURES:
            raise ValueError(f"arch must be one of {ARCHITECTURES}, got {self.arch!r}")
        if self.row_generator not in ("numpy", "torch"):
            raise ValueError(f"unknown row_generator {self.row_generator!r}")
        if self.center_factors and self.arch != "fast":
            raise ValueError("center_factors applies to arch='fast' only")


class _TwoStage:
    """The source model and the target model of one nuisance."""

    def __init__(self, cfg: TraceNNConfig, loss: str, input_dim: int,
                 device: torch.device, projections):
        self.device = device

        def train_config(lr):
            return TrainConfig(cfg.epochs, cfg.batch_size, lr, cfg.patience,
                               cfg.min_delta, cfg.tau, loss, cfg.restore_best)

        target_width = cfg.target_width or cfg.width // 2
        if cfg.arch == "lasso":
            self.source = LassoTrainer(cfg.lasso_alpha, loss, cfg.clip)
            self.target = LassoTrainer(cfg.lasso_alpha, loss, cfg.clip)
            return
        if cfg.arch == "fast":
            (w_source, center_source), (w_target, center_target) = projections
            source = FASTNN(input_dim, w_source, depth=cfg.depth, width=cfg.width,
                            sparsity=cfg.sparsity, center=center_source, clip=cfg.clip)
            target = FASTNN(input_dim, w_target, depth=cfg.depth, width=target_width,
                            sparsity=cfg.target_sparsity, signal=True, center=center_target,
                            clip=cfg.clip)
        else:
            source = VanillaNN(input_dim, depth=cfg.depth, width=cfg.width, clip=cfg.clip)
            target = VanillaNN(input_dim, depth=cfg.depth, width=target_width, signal=True,
                               clip=cfg.clip)
        self.source = Trainer(source, train_config(cfg.learning_rate), device)
        self.target = Trainer(target, train_config(
            cfg.target_learning_rate or cfg.learning_rate), device)

    def fit(self, source_split, target_split, *, bounded: bool) -> _TwoStage:
        """Train the source model, then the target model on top of its predictions.

        Each split is ``(X_train, X_val, y_train, y_val)``. ``bounded`` marks a quantity that is
        a probability and passes through a sigmoid.
        """
        for trainer, (X, X_val, y, y_val) in ((self.source, source_split),
                                              (self.target, target_split)):
            signals = {}
            if trainer is self.target:
                # The target model sees the source output before the sigmoid.
                signals = {"s_train": self._signal(X), "s_val": self._signal(X_val)}
            trainer.fit(X, y, X_val, y_val, bounded=bounded,
                        penalty=penalty_weight(X), **signals)
        return self

    def _signal(self, X) -> torch.Tensor:
        """The source model's prediction, which the target model receives as an input."""
        return self.source.predict(X).to(self.device)

    def predict(self, X, *, bounded: bool) -> np.ndarray:
        """The target model's predictions for the rows of ``X``."""
        return self.target.predict(X, s_hat=self._signal(X), bounded=bounded).cpu().numpy().ravel()


class TraceNN:
    """Estimate the target's nuisances by transfer from the source.

    Example::

        nuisances = TraceNN(TraceNNConfig(epochs=30)).fit(task)

    Random numbers come from the global NumPy and PyTorch generators, so seed both for
    reproducible results.
    """

    config_class = TraceNNConfig

    def __init__(self, config: TraceNNConfig = TraceNNConfig(), device: str = "auto"):
        self.config = config
        self.policy = AIPWPolicy(clip=(config.clip, 1 - config.clip))
        self.device = resolve_device(device)
        self._start = StartVectors(config.factor_start)

    def fit(self, task: Task) -> Nuisances:
        """Train on ``task`` and predict every target row not reserved for the projection."""
        cfg = self.config
        source, target = task.source, task.target
        keep_p = np.ones(len(source), dtype=bool)
        keep_q = np.ones(len(target), dtype=bool)
        projections, gate = None, None
        if cfg.arch == "fast":
            for keep, m in ((keep_p, cfg.m_source), (keep_q, cfg.m_target)):
                if cfg.row_generator == "numpy":
                    keep[np.random.choice(len(keep), m, replace=False)] = False
                else:
                    keep[random_order(len(keep), "torch")[:m]] = False
            projections, gate = self._project(
                np.asarray(source.X[~keep_p], dtype=np.float32),
                np.asarray(target.X[~keep_q], dtype=np.float32))

        X_p, T_p, Y_p = self._tensors(source, keep_p)
        X_q, T_q, Y_q = self._tensors(target, keep_q)
        input_dim = X_p.shape[1]
        propensity = _TwoStage(cfg, cfg.propensity_loss, input_dim, self.device, projections)
        # As in the paper, the same model is trained for mu1 and then, from the weights
        # it has reached, for mu0.
        outcome = _TwoStage(cfg, cfg.outcome_loss, input_dim, self.device, projections)
        bounded_outcome = cfg.outcome_loss == "bce"

        info = {"n_reserved_source": int((~keep_p).sum()),
                "n_reserved_target": int((~keep_q).sum()), "val_loss": {}}
        if gate is not None:
            info["shift_gate"] = {"shift": gate.shift, "delta": cfg.delta, "borrow": gate.borrow}

        def record(name: str, model: _TwoStage) -> None:
            info["val_loss"][name] = {"source": model.source.best_val_loss,
                                      "target": model.target.best_val_loss}

        def split(X, y):
            return split_train_val(X, y, cfg.val_ratio, cfg.row_generator)

        propensity.fit(split(X_p, T_p), split(X_q, T_q), bounded=True)
        pi = propensity.predict(X_q, bounded=True)
        record("pi", propensity)
        mu = {}
        for arm in (1, 0):
            in_p, in_q = T_p[:, 0] == arm, T_q[:, 0] == arm
            outcome.fit(split(X_p[in_p], Y_p[in_p]), split(X_q[in_q], Y_q[in_q]),
                        bounded=bounded_outcome)
            mu[arm] = outcome.predict(X_q, bounded=bounded_outcome)
            record(f"mu{arm}", outcome)
        return Nuisances(pi, mu[0], mu[1], np.flatnonzero(keep_q), info)

    def _project(self, X_p: np.ndarray, X_q: np.ndarray):
        """Learn the source and target projections from the reserved rows."""
        cfg = self.config
        center_p = center_q = None
        if cfg.center_factors:
            center_p, center_q = X_p.mean(axis=0), X_q.mean(axis=0)
            X_p, X_q = X_p - center_p, X_q - center_q
        w_source = projection_matrix(X_p, cfg.r_bar, self._start)
        if cfg.factor_start == "arpack":
            # The paper's program computed the source projection twice.
            self._start.next(X_p.shape[1], X_p.dtype)
        gate: ProjectionGate = gated_projection(X_q, X_p, cfg.r_bar, cfg.delta, self._start)
        return ((w_source, center_p), (gate.projection, center_q)), gate

    def _tensors(self, domain, keep):
        """The rows in ``keep`` as tensors on the training device."""
        return (as_tensor(domain.X[keep], self.device),
                as_tensor(domain.T[keep], self.device)[:, None],
                as_tensor(domain.Y[keep], self.device)[:, None])
