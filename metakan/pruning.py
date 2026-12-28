"""Structured KAN pruning. Each search variable controls a whole edge."""

from dataclasses import dataclass

import numpy as np
import torch

from ._base import Classification, Regression
from ._network import Network, loss
from .gradient import _Gradient
from .search import minimize


@dataclass(frozen=True)
class EdgeLoss:
    net: Network
    data: tuple
    dense: np.ndarray
    penalty: float

    def masked(self, keep):
        # Flattening order agrees with Network.__call__: output, input, basis.
        params = self.dense.copy()
        p = e = 0
        for out, inp, width in self.net.shapes:
            count = out * inp
            stop = p + count * width
            params[p:stop].reshape(count, width)[~keep[e : e + count]] = 0
            e += count
            p = stop + out  # preserve node biases
        return torch.from_numpy(params)

    def __call__(self, candidate):
        keep = candidate >= 0.5
        data = tuple(torch.from_numpy(a) for a in self.data)
        return loss(self.net, self.masked(keep), data).item() + self.penalty * keep.mean()


class _Pruned(_Gradient):
    def __init__(
        self,
        hidden_layers=(8,),
        basis="spline",
        grid_size=5,
        epochs=100,
        learning_rate=0.03,
        batch_size=None,
        validation_fraction=0.0,
        patience=None,
        random_state=None,
        optim="OriginalGWO",
        optim_params=None,
        mode="single",
        n_workers=None,
        termination=None,
        penalty=0.01,
    ):
        super().__init__(
            hidden_layers,
            basis,
            grid_size,
            epochs,
            learning_rate,
            batch_size,
            validation_fraction,
            patience,
            random_state,
        )
        self.optim = optim
        self.optim_params = optim_params
        self.mode = mode
        self.n_workers = n_workers
        self.termination = termination
        self.penalty = penalty

    def _train(self, train, validation, rng):
        if not np.isfinite(self.penalty) or self.penalty < 0:
            raise ValueError("penalty must be finite and nonnegative")
        dense = super()._train(train, validation, rng)
        objective = EdgeLoss(self.network_, tuple(a.numpy() for a in train), dense.numpy(), self.penalty)
        edges = sum(out * inp for out, inp, _ in self.network_.shapes)
        full = np.ones(edges)
        best = minimize(self, objective, np.zeros(edges), full)
        self.dense_fitness_ = objective(full)
        # Keep the dense checkpoint if all sampled masks were worse.
        self.edge_mask_ = (best if self.best_fitness_ <= self.dense_fitness_ else full) >= 0.5
        self.n_active_edges_ = int(self.edge_mask_.sum())
        self.selected_fitness_ = min(self.best_fitness_, self.dense_fitness_)
        return objective.masked(self.edge_mask_)


class PrunedKanRegressor(Regression, _Pruned):
    """Fit with Adam, then select entire edge functions using penalized MSE."""


class PrunedKanClassifier(Classification, _Pruned):
    """Fit with Adam, then select entire edges using penalized cross entropy."""
