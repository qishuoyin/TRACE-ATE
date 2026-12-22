"""The two network architectures: FAST-NN, and a plain ReLU network."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
from torch import nn

CLIP = 0.1      # propensities stay within [CLIP, 1 - CLIP] unless another bound is given


def _relu_stack(input_dim: int, width: int, depth: int) -> nn.Sequential:
    """``depth`` hidden ReLU layers followed by one linear output."""
    layers = [("linear1", nn.Linear(input_dim, width)), ("relu1", nn.ReLU())]
    for i in range(2, depth + 1):
        layers += [(f"linear{i}", nn.Linear(width, width)), (f"relu{i}", nn.ReLU())]
    layers.append((f"linear{depth + 1}", nn.Linear(width, 1)))
    return nn.Sequential(OrderedDict(layers))


def _bounded(pred: torch.Tensor, clip: float) -> torch.Tensor:
    """Turn a network's output into a propensity within ``[clip, 1 - clip]``."""
    return torch.clamp(torch.sigmoid(pred), clip, 1 - clip)


class FASTNN(nn.Module):
    """Factor Augmented Sparse Throughput network.

    High-dimensional covariates are summarized in two ways: by a fixed projection onto
    ``r_bar`` estimated factors, and by ``sparsity`` learned linear combinations with sparse
    weights. Both summaries enter a ReLU network. With ``signal=True`` the network also
    receives the source prediction ``s_hat``; TRACE-NN uses this form on the target.
    """

    def __init__(self, input_dim: int, projection: np.ndarray, *, depth: int,
                 width: int, sparsity: int, signal: bool = False,
                 center: np.ndarray | None = None, clip: float = CLIP):
        super().__init__()
        self.signal, self.clip = signal, clip
        r_bar = projection.shape[1]
        self.diversified_projection = nn.Linear(input_dim, r_bar, bias=False)
        weights = torch.tensor(projection.T, dtype=torch.float32) / input_dim
        self.diversified_projection.weight = nn.Parameter(weights, requires_grad=False)
        self.register_buffer("center", None if center is None else
                             torch.tensor(center, dtype=torch.float32))
        self.variable_selection = nn.Linear(input_dim, sparsity, bias=False)
        self.relu_stack = _relu_stack(r_bar + sparsity + int(signal), width, depth)

    def forward(self, x, s_hat=None, bounded: bool = False):
        if self.center is not None:
            x = x - self.center
        parts = [self.diversified_projection(x), self.variable_selection(x)]
        if self.signal:
            if s_hat is None:
                raise ValueError("a target correction network needs s_hat")
            parts.append(s_hat)
        pred = self.relu_stack(torch.cat(parts, dim=-1))
        return _bounded(pred, self.clip) if bounded else pred

    def selection_penalty(self, tau: float) -> torch.Tensor:
        """Penalty that keeps the learned linear combinations sparse.

        It grows linearly with each weight's size and is constant above ``tau``, so large
        weights are not shrunk.
        """
        return torch.clamp(torch.abs(self.variable_selection.weight) / tau, max=1.0).sum()


class VanillaNN(nn.Module):
    """Plain ReLU network on the raw covariates."""

    def __init__(self, input_dim: int, *, depth: int, width: int, signal: bool = False,
                 clip: float = CLIP):
        super().__init__()
        self.signal, self.clip = signal, clip
        self.network = _relu_stack(input_dim + int(signal), width, depth)

    def forward(self, x, s_hat=None, bounded: bool = False):
        if self.signal:
            if s_hat is None:
                raise ValueError("a target correction network needs s_hat")
            x = torch.cat((x, s_hat), dim=-1)
        pred = self.network(x)
        return _bounded(pred, self.clip) if bounded else pred
