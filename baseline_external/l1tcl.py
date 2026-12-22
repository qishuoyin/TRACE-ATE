"""l1-TCL: DragonNet or TARNet with an l1-penalized transfer step.

The networks and the loss are the authors' code. This module trains them on arrays in
memory, first with Adam and then with SGD. For transfer, each source weight is frozen and
gets a trainable change. The changes are penalized, so without a shift the target network
stays equal to the source network.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.optim import SGD, Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import random_split

from trace_ate.core import AIPWPolicy, Nuisances, Task
from trace_ate.neural.training import resolve_device
from trace_ate.options import option

from .checkouts import import_l1tcl

SGD_PATIENCE = 40


@dataclass(frozen=True)
class L1TCLConfig:
    """l1-TCL."""

    network: str = option("dragonnet", "dragonnet or tarnet")
    train: str = option("transfer", "transfer: train on the source, then adapt; target or "
                        "pooled: one network on the target rows, or on all rows",
                        choices=("transfer", "target", "pooled"))
    adam_epochs: int = option(100, "maximum Adam epochs")
    sgd_epochs: int = option(300, "maximum SGD epochs")
    adam_patience: int = option(2, "early-stopping patience of Adam")
    batch_size: int = option(64, "mini-batch size")
    learning_rate: float = option(1e-3, "learning rate")
    transfer_learning_rate: float = option(1e-3, "learning rate of the transfer stage")
    l1_reg: float = option(1e-3, "l1 penalty on the transferred change")
    val_ratio: float = option(0.2, "validation share")
    restore_best: bool = option(
        True, "keep the best epoch instead of the last")
    trim: float = option(0.05, "drop target rows with propensities outside [trim, 1 - trim]")
    init_seed: int | None = option(None, "seed used by the network constructors (default: the "
                                         "seed of the run)")

    def __post_init__(self) -> None:
        if self.network not in ("dragonnet", "tarnet"):
            raise ValueError(f"unknown network {self.network!r}")
        if self.train not in ("transfer", "target", "pooled"):
            raise ValueError(f"unknown train {self.train!r}")


class L1TCL:
    """One network for propensity and outcomes, trained on the source, then adapted."""

    config_class = L1TCLConfig

    def __init__(self, config: L1TCLConfig = L1TCLConfig(), device: str = "auto"):
        self.config = config
        # Rows with extreme propensities are dropped, not clipped, as in the authors' estimator.
        self.policy = AIPWPolicy(clip=None, trim=config.trim)
        self.device = resolve_device(device)

    def fit(self, task: Task) -> Nuisances:
        """Train on the source, adapt to the target, and predict the target rows."""
        cfg, models = self.config, import_l1tcl()
        source, target = task.source, task.target
        base, transfer = ((models.DragonNet, models.DragonNet_transfer)
                          if cfg.network == "dragonnet" else
                          (models.TarNet, models.TarNet_transfer))
        p, rows = target.X.shape[1], np.arange(len(target))

        # The constructors reset PyTorch's generator, so they need a seed of their own.
        seed = torch.initial_seed() if cfg.init_seed is None else cfg.init_seed
        network = base(in_features=p, seed=seed)
        if cfg.train != "transfer":
            domains = [target] if cfg.train == "target" else [source, target]
            X, T, Y = (np.concatenate([getattr(d, name) for d in domains])
                       for name in ("X", "T", "Y"))
            pi, mu0, mu1, loss = self._train(models, network, X, T, Y, cfg.learning_rate)
            pi, mu0, mu1 = (v[-len(target):] for v in (pi, mu0, mu1))
            return Nuisances(pi, mu0, mu1, rows, {"val_loss": {"joint": {cfg.train: loss}}})

        *_, source_loss = self._train(models, network, source.X, source.T, source.Y,
                                      cfg.learning_rate)
        frozen = {name: param.detach().clone() for name, param in network.named_parameters()}
        correction = transfer(in_features=p, parm=frozen, seed=seed)
        pi, mu0, mu1, target_loss = self._train(
            models, correction, target.X, target.T, target.Y,
            cfg.transfer_learning_rate, l1_reg=cfg.l1_reg)
        return Nuisances(pi, mu0, mu1, rows, {
            "val_loss": {"joint": {"source": source_loss, "target": target_loss}}})

    def _train(self, models, network, X, T, Y, lr: float, l1_reg: float = 0.0):
        """Train one network, with Adam first and SGD second."""
        cfg = self.config
        network = network.to(self.device)
        Y = np.asarray(Y).reshape(-1, 1)
        scaler = StandardScaler()
        labels = np.concatenate([scaler.fit_transform(Y), np.asarray(T).reshape(-1, 1)], axis=1)
        x = torch.from_numpy(np.asarray(X)).float().to(self.device)
        labels = torch.from_numpy(labels).float().to(self.device)

        train, val = random_split(range(len(x)), [1 - cfg.val_ratio, cfg.val_ratio])
        train_batches = _batches(x, labels, train.indices, cfg.batch_size)
        val_batches = _batches(x, labels, val.indices, 500)

        def loss_on(batch):
            loss = models.dragonnet_loss_binarycross(network(batch[0]), batch[1])
            if l1_reg > 0:
                loss = loss + l1_reg * sum(w.abs().sum() for w in network.parameters())
            return loss

        def validation_loss() -> float:
            network.eval()
            with torch.no_grad():
                return float(sum(loss_on(b) for b in val_batches) / len(val_batches))

        def groups():
            return [{"params": network.representation_block.parameters()},
                    {"params": network.t_predictions.parameters()},
                    {"params": network.t0_head.parameters(), "weight_decay": 0.01},
                    {"params": network.t1_head.parameters(), "weight_decay": 0.01}]

        adam = Adam(groups(), lr=lr)
        sgd = SGD(groups(), lr=lr * 0.01, momentum=0.9)
        phases = ((adam, cfg.adam_epochs, cfg.adam_patience, 1e-8),
                  (sgd, cfg.sgd_epochs, SGD_PATIENCE, 0.0))
        best, best_state = float("inf"), None
        for optimizer, epochs, patience, threshold in phases:
            scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5,
                                          threshold=threshold)
            phase_best, stale = float("inf"), 0
            for _ in range(epochs):
                network.train()
                for batch in train_batches:
                    optimizer.zero_grad()
                    loss_on(batch).backward()
                    optimizer.step()
                val_loss = validation_loss()
                if val_loss < best:
                    best = val_loss
                    if cfg.restore_best:
                        best_state = {k: v.clone() for k, v in network.state_dict().items()}
                if val_loss < phase_best:
                    phase_best, stale = val_loss, 0
                elif val_loss > phase_best:
                    stale += 1
                    if stale >= patience:
                        break
                scheduler.step(val_loss)
        if best_state is not None:
            network.load_state_dict(best_state)

        network.eval()
        with torch.no_grad():
            pred = network(x).cpu().numpy()
        mu0 = scaler.inverse_transform(pred[:, :1]).ravel()
        mu1 = scaler.inverse_transform(pred[:, 1:2]).ravel()
        return pred[:, 2].ravel(), mu0, mu1, best


def _batches(x, labels, indices, size: int):
    """Mini-batches in a fixed order. As in the authors' code, epochs are not reshuffled."""
    index = torch.as_tensor(list(indices), device=x.device)
    return [(x[part], labels[part]) for part in index.split(size)]
