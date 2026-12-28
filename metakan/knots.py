"""Optimize nonuniform cubic spline grids independently per input."""

import numpy as np
import torch
from torch.nn import functional as F

from ._base import Classification, Regression
from .geometry import GeometryLoss, _Geometry


class AdaptiveSpline:
    def __init__(self, log_ratios):
        # The last interval is the reference, eliminating a redundant variable.
        lengths = np.exp(np.pad(log_ratios, ((0, 0), (0, 1))))
        lengths *= 2 / lengths.sum(axis=1, keepdims=True)
        interior = -1 + np.cumsum(lengths[:, :-1], axis=1)
        self.grid = np.pad(interior, ((0, 0), (1, 1)), constant_values=(-1.0, 1.0))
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
    def make_basis(self, candidate):
        return AdaptiveSpline(candidate.reshape(self.net.widths[0], -1))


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
    ):
        super().__init__(
            "spline",
            grid_size,
            optim,
            optim_params,
            bound,
            mode,
            n_workers,
            termination,
            random_state,
            alpha,
        )

    def _objective(self, data):
        if self.grid_size < 2:
            raise ValueError("Knot search requires grid_size >= 2")
        return KnotLoss(self.network_, data, self.alpha), (self.grid_size - 1) * self.n_features_in_

    def _record_basis(self, basis):
        self.grid_ = basis.grid.copy()


class KnotKanRegressor(Regression, _Knot):
    """Learn nonuniform grids with MEALPY and cubic coefficients with ridge."""


class KnotKanClassifier(Classification, _Knot):
    """Learn nonuniform grids with MEALPY and cubic coefficients with logistic regression."""
