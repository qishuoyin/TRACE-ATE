"""L1-penalized linear models with the same interface as the neural trainer."""

from __future__ import annotations

import logging

import numpy as np
import torch
from sklearn.linear_model import Lasso, LogisticRegression

from .networks import CLIP

log = logging.getLogger(__name__)


class LassoTrainer:
    """A linear model that can take the place of :class:`~trace_ate.neural.training.Trainer`.

    With ``loss="mse"``, the propensity is also fitted by linear regression, and its
    prediction is passed through a sigmoid; this is the paper's setting. With ``loss="bce"``
    the model is a logistic regression.
    """

    def __init__(self, alpha: float = 0.01, loss: str = "mse", clip: float = CLIP):
        if loss not in ("mse", "bce"):
            raise ValueError(f"loss must be 'mse' or 'bce', got {loss!r}")
        self.alpha, self.loss, self.clip = alpha, loss, clip
        self.model = None
        self.best_val_loss = float("nan")
        self.epochs_run = 0

    @staticmethod
    def _design(X, s_hat: torch.Tensor | None) -> np.ndarray:
        """The covariates, plus the source prediction as a last column if there is one."""
        X = np.asarray(X.cpu() if isinstance(X, torch.Tensor) else X)
        return X if s_hat is None else np.hstack([X, s_hat.cpu().numpy()])

    def fit(self, X_train, y_train, X_val, y_val, *, penalty: float = 0.0,
            s_train=None, s_val=None, bounded: bool = False) -> LassoTrainer:
        """Fit on the training rows and record the squared error on the validation rows.

        ``penalty`` is accepted for compatibility with the neural trainer and is not used.
        """
        X, y = self._design(X_train, s_train), y_train.cpu().numpy().ravel()
        if self.loss == "mse":
            self.model = Lasso(alpha=self.alpha, tol=1e-3).fit(X, y)
        else:
            self.model = LogisticRegression(
                penalty="l1", solver="saga", C=1.0 / self.alpha, tol=1e-3).fit(X, y.astype(int))
        held = self.predict(X_val, s_hat=s_val, bounded=bounded).numpy().ravel()
        self.best_val_loss = float(np.mean((held - y_val.cpu().numpy().ravel()) ** 2))
        log.debug("lasso: %d of %d coefficients non-zero",
                  int(np.count_nonzero(self.model.coef_)), X.shape[1])
        return self

    def predict(self, X, *, s_hat=None, bounded: bool = False) -> torch.Tensor:
        """Predictions as a column; ``bounded`` returns a clipped probability."""
        design = self._design(X, s_hat)
        if self.loss == "mse":
            pred = self.model.predict(design)
            if bounded:
                pred = 1.0 / (1.0 + np.exp(-pred))
        else:
            pred = self.model.predict_proba(design)[:, 1]
        if bounded:
            pred = np.clip(pred, self.clip, 1 - self.clip)
        return torch.from_numpy(pred.reshape(-1, 1).astype(np.float32))
