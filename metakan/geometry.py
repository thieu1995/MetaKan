"""Optimize the location and scale of each input's basis family."""

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge

from ._base import Classification, Regression, positive
from ._network import Network, loss
from .search import _Search, minimize


@dataclass(frozen=True)
class WarpedBasis:
    basis: object
    shift: np.ndarray
    scale: np.ndarray

    @property
    def width(self):
        return self.basis.width

    def __call__(self, x):
        return self.basis((x - torch.from_numpy(self.shift)) * torch.from_numpy(self.scale))


@dataclass(frozen=True)
class GeometryLoss:
    net: Network
    data: tuple
    alpha: float

    def make_basis(self, candidate):
        shift, log_scale = np.split(candidate, 2)
        return WarpedBasis(self.net.basis, shift.copy(), np.exp(log_scale))

    def solve(self, candidate):
        basis = self.make_basis(candidate)
        x, y = self.data
        design = basis(torch.from_numpy(x)).flatten(1).numpy()
        if self.net.widths[-1] == 1:
            linear = Ridge(alpha=self.alpha, solver="svd").fit(design, y)
            coef = linear.coef_
            bias = np.atleast_1d(linear.intercept_)
        else:
            # scikit-learn 1.10 added alpha as the reciprocal of C.
            reg = (
                {"alpha": self.alpha}
                if "alpha" in LogisticRegression().get_params()
                else {"C": 1 / self.alpha}
            )
            linear = LogisticRegression(solver="lbfgs", max_iter=500, **reg).fit(design, y)
            coef, bias = linear.coef_, linear.intercept_
            if len(bias) == 1:
                # A binary logistic model returns one log-odds vector.
                coef = np.vstack([np.zeros_like(coef), coef])
                bias = np.array([0.0, bias[0]])
        weights = torch.from_numpy(np.concatenate([coef.ravel(), bias]))
        return Network(self.net.widths, basis), weights

    def __call__(self, candidate):
        net, weights = self.solve(candidate)
        data = tuple(torch.from_numpy(a) for a in self.data)
        return loss(net, weights, data).item()


class _Geometry(_Search):
    def __init__(
        self,
        basis="spline",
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
            (), basis, grid_size, optim, optim_params, bound, mode, n_workers, termination, random_state
        )
        self.alpha = alpha

    def _objective(self, data):
        return GeometryLoss(self.network_, data, self.alpha), 2 * self.n_features_in_

    def _record_basis(self, basis):
        self.shift_ = basis.shift.copy()
        self.scale_ = basis.scale.copy()

    def _train(self, train, validation, rng):
        positive("bound", self.bound)
        positive("alpha", self.alpha)
        if self.bound > 10:
            raise ValueError("bound must not exceed 10 for log-scale search")
        objective, dim = self._objective(tuple(a.numpy() for a in train))
        upper = np.full(dim, self.bound, dtype=float)
        best = minimize(self, objective, -upper, upper)
        self.network_, params = objective.solve(best)
        self._record_basis(self.network_.basis)
        self.n_iter_ = len(self.search_curve_)
        return params


class GeometryKanRegressor(Regression, _Geometry):
    """Search input shifts and log-scales with an inner ridge solve."""


class GeometryKanClassifier(Classification, _Geometry):
    """Search input shifts and log-scales with an inner logistic fit."""
