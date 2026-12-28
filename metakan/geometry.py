"""Optimize the location and scale of each input's basis family."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge

from ._base import Classification, Regression, positive
from ._network import Network, loss
from .gradient import adam_steps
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
    hidden: np.ndarray
    validation: tuple = None

    @property
    def block_sizes(self):
        return [2 * n for n in self.net.widths[:-1]]

    def make_basis(self, base, block):
        shift, log_scale = np.split(block, 2)
        return WarpedBasis(base, shift.copy(), np.exp(log_scale))

    def solve(self, candidate):
        blocks = np.split(candidate, np.cumsum(self.block_sizes)[:-1])
        bases = tuple(self.make_basis(base, block) for base, block in zip(self.net.bases, blocks))
        net = Network(self.net.widths, bases if len(bases) > 1 else bases[0])
        x, y = self.data
        design = net.design(torch.from_numpy(x), torch.from_numpy(self.hidden)).numpy()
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
        weights = torch.from_numpy(np.concatenate([self.hidden, coef.ravel(), bias]))
        return net, weights

    def score_loss(self, net, weights):
        data = tuple(torch.from_numpy(a) for a in (self.validation or self.data))
        return loss(net, weights, data).item()

    def __call__(self, candidate):
        return self.score_loss(*self.solve(candidate))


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
        hidden_layers=(),
        pretrain_epochs=40,
        learning_rate=0.03,
        validation_fraction=0.0,
    ):
        super().__init__(
            hidden_layers,
            basis,
            grid_size,
            optim,
            optim_params,
            bound,
            mode,
            n_workers,
            termination,
            random_state,
        )
        self.alpha = alpha
        self.pretrain_epochs = pretrain_epochs
        self.learning_rate = learning_rate
        self.validation_fraction = validation_fraction

    objective_type = GeometryLoss

    def _record_bases(self, bases):
        self.shifts_ = tuple(b.shift.copy() for b in bases)
        self.scales_ = tuple(b.scale.copy() for b in bases)
        self.shift_ = self.shifts_[0]
        self.scale_ = self.scales_[0]

    def _pretrain(self, train, rng):
        self.pretrain_curve_ = []
        if not self.network_.hidden_size:
            return np.empty(0)
        params = self.network_.initialize(rng)
        if self.pretrain_epochs:
            steps = adam_steps(
                self.network_, params, train, rng, self.pretrain_epochs, self.learning_rate
            )
            for params, value in steps:
                self.pretrain_curve_.append(value)
        # Discard the temporary output layer. Each candidate gets a fresh readout.
        return params[: self.network_.hidden_size].numpy().copy()

    def _train(self, train, validation, rng):
        positive("bound", self.bound)
        positive("alpha", self.alpha)
        positive("learning_rate", self.learning_rate)
        if (
            isinstance(self.pretrain_epochs, bool)
            or not isinstance(self.pretrain_epochs, Integral)
            or self.pretrain_epochs < 0
        ):
            raise ValueError("pretrain_epochs must be a nonnegative integer")
        if self.bound > 10:
            raise ValueError("bound must not exceed 10 for log-scale search")
        objective = self.objective_type(
            self.network_,
            tuple(a.numpy() for a in train),
            self.alpha,
            self._pretrain(train, rng),
            None if validation is None else tuple(a.numpy() for a in validation),
        )
        upper = np.full(sum(objective.block_sizes), self.bound, dtype=float)
        reference = np.zeros_like(upper)
        if self.optim is None:
            # Matched control for measuring the benefit of geometry search.
            self.network_, params = objective.solve(reference)
            self.reference_fitness_ = self.selected_fitness_ = objective.score_loss(
                self.network_, params
            )
            self._record_bases(self.network_.bases)
            self.search_dim_ = self.n_iter_ = 0
            self.search_curve_ = []
            self.mode_ = self.n_workers_ = None
            return params
        best = minimize(self, objective, -upper, upper)
        self.selected_fitness_ = self.best_fitness_
        if self.network_.hidden_size:
            # Protect the pretrained geometry against an unlucky population.
            self.reference_fitness_ = objective(reference)
            if self.reference_fitness_ < self.best_fitness_:
                best = reference
                self.selected_fitness_ = self.reference_fitness_
        self.network_, params = objective.solve(best)
        self._record_bases(self.network_.bases)
        self.n_iter_ = len(self.search_curve_)
        return params


class GeometryKanRegressor(Regression, _Geometry):
    """Search layer-wise shifts and log-scales with an inner ridge solve."""


class GeometryKanClassifier(Classification, _Geometry):
    """Search layer-wise shifts and log-scales with an inner logistic fit."""
