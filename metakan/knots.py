"""Optimize nonuniform linear or cubic grids independently per layer input."""

import numpy as np
import torch
from torch.nn import functional as F

from ._base import Classification, Regression
from ._network import P1, Spline
from .geometry import GeometryLoss, _Geometry


def ordered_grid(log_ratios):
    # The last interval is the reference, eliminating a redundant variable.
    lengths = np.exp(np.pad(log_ratios, ((0, 0), (0, 1))))
    lengths *= 2 / lengths.sum(axis=1, keepdims=True)
    interior = -1 + np.cumsum(lengths[:, :-1], axis=1)
    return np.pad(interior, ((0, 0), (1, 1)), constant_values=(-1.0, 1.0))


class AdaptiveSpline:
    def __init__(self, log_ratios):
        self.grid = ordered_grid(log_ratios)
        lengths = np.diff(self.grid)
        left = -1 - lengths[:, :1] * np.arange(3, 0, -1)
        right = 1 + lengths[:, -1:] * np.arange(1, 4)
        self.knots = np.hstack([left, self.grid, right])
        self.width = lengths.shape[1] + 4

    def __call__(self, x):
        z = x.tanh().unsqueeze(-1)
        t = torch.from_numpy(self.knots)
        terms = ((t[:, :-1] <= z) & (z < t[:, 1:])).to(x.dtype)
        # Cox-de Boor recursion with three exterior knots on either side.
        for degree in range(1, 4):
            span = t[:, degree:] - t[:, :-degree]
            w = (z - t[:, :-degree]) / span
            terms = w[..., :-1] * terms[..., :-1] + (1 - w[..., 1:]) * terms[..., 1:]
        return torch.cat((terms, F.silu(x).unsqueeze(-1)), dim=-1)


class KnotLoss(GeometryLoss):
    @property
    def block_sizes(self):
        return [(b.size - 1) * n for b, n in zip(self.net.bases, self.net.widths[:-1])]

    def make_basis(self, base, block):
        ratios = block.reshape(-1, base.size - 1)
        if isinstance(base, P1):
            return P1(base.size, ordered_grid(ratios))
        return AdaptiveSpline(ratios)


class _Knot(_Geometry):
    def __init__(
        self,
        grid_size=5,
        optim="OriginalGWO",
        optim_params=None,
        bound=1.0,
        mode="single",
        n_workers=None,
        termination=None,
        random_state=None,
        alpha=0.1,
        hidden_layers=(),
        pretrain_epochs=40,
        learning_rate=0.03,
        validation_fraction=0.0,
        basis="spline",
    ):
        super().__init__(
            basis,
            grid_size,
            optim,
            optim_params,
            bound,
            mode,
            n_workers,
            termination,
            random_state,
            alpha,
            hidden_layers,
            pretrain_epochs,
            learning_rate,
            validation_fraction,
        )

    objective_type = KnotLoss

    def _train(self, train, validation, rng):
        if not all(isinstance(b, (Spline, P1)) for b in self.network_.bases):
            raise ValueError("Knot search supports only spline and p1 bases")
        if self.grid_size < 2:
            raise ValueError("Knot search requires grid_size >= 2")
        return super()._train(train, validation, rng)

    def _record_bases(self, bases):
        self.grids_ = tuple(b.grid.copy() for b in bases)
        self.grid_ = self.grids_[0]


class KnotKanRegressor(Regression, _Knot):
    """Learn nonuniform grids with MEALPY and edge coefficients with ridge."""


class KnotKanClassifier(Classification, _Knot):
    """Learn nonuniform grids with MEALPY and edge coefficients with logistic regression."""
