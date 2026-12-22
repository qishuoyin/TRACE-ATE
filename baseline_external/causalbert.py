"""CausalBERT (Veitch, Sridhar and Blei, 2020) on the text itself.

Runs the authors' PyTorch code with its default settings: DistilBERT on the beginning of
each text, trained jointly on treatment, outcome and masked words. Their code expects an
observed confounder besides the text; there is none here, so it is constant.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trace_ate.core import AIPWPolicy, Nuisances, Task
from trace_ate.options import option

from .checkouts import import_causalbert


@dataclass(frozen=True)
class CausalBERTConfig:
    """CausalBERT."""

    pooled: bool = option(False, "train one model on source + target rows")
    max_length: int = option(128, "word pieces read of each text")


class CausalBERT:
    """Fits CausalBERT. The covariates ``X`` of the task must be the stories themselves."""

    config_class = CausalBERTConfig
    policy = AIPWPolicy(clip=None, trim=0.03)

    def __init__(self, config: CausalBERTConfig = CausalBERTConfig(), device: str = "auto"):
        self.config = config            # their code chooses the device itself

    def fit(self, task: Task) -> Nuisances:
        train = [task.source, task.target] if self.config.pooled else [task.target]
        stories, T, Y = ([v for d in train for v in getattr(d, name).tolist()]
                         for name in ("X", "T", "Y"))
        wrapper = import_causalbert().CausalBertWrapper(max_length=self.config.max_length)
        wrapper.train(stories, [0] * len(stories), T, Y)
        g, q0, q1 = self._predict(wrapper, task.target.X.tolist()).T
        return Nuisances(g, q0, q1, np.arange(len(task.target)), {})

    @staticmethod
    def _predict(wrapper, stories) -> np.ndarray:
        """Predicted propensity and outcomes, one row per story."""
        import torch

        wrapper.model.eval()
        device = next(wrapper.model.parameters()).device
        loader = wrapper.build_dataloader(stories, [0] * len(stories), sampler="sequential")
        out = []
        with torch.no_grad():
            for batch in loader:
                ids, lengths, mask, C, T, _ = (x.to(device) for x in batch)
                g, q0, q1, *_ = wrapper.model(ids, lengths, mask, C, T, use_mlm=False)
                out.append(torch.stack([g, q0, q1], dim=1).cpu().numpy())
        return np.concatenate(out)
