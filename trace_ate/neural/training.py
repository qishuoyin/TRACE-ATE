"""The training loop shared by all networks."""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler

from .networks import FASTNN

log = logging.getLogger(__name__)

# The penalty threshold starts at TAU_START * tau and falls linearly to tau.
TAU_START = 20


def resolve_device(name: str = "auto") -> torch.device:
    """The named device; ``"auto"`` is the GPU if there is one."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def as_tensor(array, device: torch.device) -> torch.Tensor:
    """A float32 tensor on ``device``."""
    if isinstance(array, torch.Tensor):
        return array.float().to(device)
    return torch.from_numpy(np.asarray(array, dtype=np.float32)).to(device)


@dataclass(frozen=True)
class TrainConfig:
    """Settings of the training loop. ``TraceNNConfig`` explains each of them."""

    epochs: int = 100
    batch_size: int = 64
    learning_rate: float = 1e-4
    patience: int = 64
    min_delta: float = 0.0
    tau: float = 0.005
    loss: str = "mse"               # "mse" or "bce"
    # False keeps the weights of the last epoch, as in the paper. True returns to the
    # epoch with the lowest validation loss.
    restore_best: bool = False


class _Rows(Dataset):
    """A dataset that returns a whole mini-batch at once, which is faster than row by row."""

    def __init__(self, *tensors: torch.Tensor | None):
        self.tensors = [t for t in tensors if t is not None]

    def __len__(self) -> int:
        return len(self.tensors[0])

    def __getitem__(self, index):
        return tuple(t[index] for t in self.tensors)


def _batches(x, y, s_hat, batch_size: int, shuffle: bool) -> DataLoader:
    """Mini-batches of the rows, in random order if ``shuffle``; ``s_hat`` may be None."""
    rows = _Rows(x, y, s_hat)
    order = RandomSampler(rows) if shuffle else SequentialSampler(rows)
    return DataLoader(rows, sampler=BatchSampler(order, batch_size, drop_last=False),
                      batch_size=None)


def penalty_weight(X) -> float:
    """The weight 1.5 log(p) / n of FAST-NN's sparsity penalty, for n rows of p columns."""
    return 1.5 * np.log(X.shape[1]) / len(X)


def random_order(n: int, generator: str = "numpy") -> np.ndarray:
    """The numbers 0 to n - 1 in random order, from NumPy's or PyTorch's global generator."""
    return np.random.permutation(n) if generator == "numpy" else torch.randperm(n).numpy()


def split_train_val(X, y, val_ratio: float, generator: str = "numpy"):
    """Split rows at random into ``(X_train, X_val, y_train, y_val)``."""
    n = len(X)
    n_val = int(n * val_ratio)
    if n_val < 1 or n - n_val < 1:
        raise ValueError(f"cannot split {n} rows with val_ratio={val_ratio}")
    order = torch.from_numpy(random_order(n, generator)).long().to(X.device)
    train, val = order[:n - n_val], order[n - n_val:]
    return X[train], X[val], y[train], y[val]


class Trainer:
    """Trains one network with Adam.

    The learning rate is halved when the validation loss stalls, and training stops after
    ``patience`` epochs without improvement.
    """

    def __init__(self, model: nn.Module, config: TrainConfig, device: torch.device):
        if config.loss not in ("mse", "bce"):
            raise ValueError(f"loss must be 'mse' or 'bce', got {config.loss!r}")
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.loss_fn = nn.MSELoss() if config.loss == "mse" else nn.BCELoss()
        self.best_val_loss = float("inf")
        self.epochs_run = 0

    def fit(self, X_train, y_train, X_val, y_val, *, penalty: float = 0.0,
            s_train=None, s_val=None, bounded: bool = False) -> Trainer:
        """Train the network.

        Args:
            X_train, y_train, X_val, y_val: training and validation rows.
            penalty: weight of the sparsity penalty (FAST-NN only).
            s_train, s_val: source predictions, for a network that takes them as input.
            bounded: True if the outcome is a probability.
        """
        cfg = self.config
        train = _batches(X_train, y_train, s_train, cfg.batch_size, shuffle=True)
        val = _batches(X_val, y_val, s_val, cfg.batch_size, shuffle=False)
        optimizer = Adam((p for p in self.model.parameters() if p.requires_grad),
                         lr=cfg.learning_rate)
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)
        penalized = isinstance(self.model, FASTNN) and penalty > 0

        best, best_state, stale = float("inf"), None, 0
        for epoch in range(cfg.epochs):
            start = cfg.tau * TAU_START
            tau = max(cfg.tau, start - epoch * (start - cfg.tau) / cfg.epochs)
            self.model.train()
            for x, y, *s in train:
                optimizer.zero_grad()
                pred = self.model(x, s_hat=s[0] if s else None, bounded=bounded)
                loss = self.loss_fn(pred, y)
                if penalized:
                    loss = loss + penalty * self.model.selection_penalty(tau)
                loss.backward()
                optimizer.step()

            val_loss = self._evaluate(val, bounded)
            scheduler.step(val_loss)
            self.epochs_run = epoch + 1
            if val_loss < best - cfg.min_delta:
                best, stale = val_loss, 0
                if cfg.restore_best:
                    best_state = copy.deepcopy(self.model.state_dict())
            else:
                stale += 1
                if stale >= cfg.patience:
                    break

        self.best_val_loss = best
        if best_state is not None:
            self.model.load_state_dict(best_state)
        log.debug("%s: %d epochs, best validation loss %.5f",
                  type(self.model).__name__, self.epochs_run, best)
        return self

    def _evaluate(self, batches, bounded: bool) -> float:
        """Mean loss over the validation batches."""
        self.model.eval()
        total = 0.0
        with torch.no_grad():
            for x, y, *s in batches:
                pred = self.model(x, s_hat=s[0] if s else None, bounded=bounded)
                total += self.loss_fn(pred, y).item()
        return total / len(batches)

    def predict(self, X, *, s_hat=None, bounded: bool = False) -> torch.Tensor:
        """Predictions as a column; ``bounded`` returns propensities."""
        self.model.eval()
        with torch.no_grad():
            return self.model(as_tensor(X, self.device), s_hat=s_hat, bounded=bounded)
