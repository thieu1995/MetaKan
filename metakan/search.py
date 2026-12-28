"""Shared MEALPY adapter and derivative-free coefficient search."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch

from ._base import BaseKan, Classification, Regression, positive
from ._network import Network, loss


def minimize(model, objective, lower, upper):
    """Run a fresh optimizer. Keep only the solution and scalar history."""
    from mealpy import FloatVar, get_all_optimizers

    optimizers = get_all_optimizers(verbose=False)
    if model.optim not in optimizers:
        raise ValueError(f"Unknown MEALPY optimizer {model.optim!r}")
    options = {"epoch": 20, "pop_size": 20}
    if model.optim_params is not None:
        options.update(deepcopy(model.optim_params))
    solver = optimizers[model.optim](**options)
    parallel = model.mode in ("thread", "process")
    if model.mode not in ("single", "swarm", "thread", "process"):
        raise ValueError("mode must be single, swarm, thread or process")
    if parallel and not solver.is_parallelizable:
        raise ValueError(f"{model.optim} does not support parallel evaluation")
    if not parallel and model.n_workers is not None:
        raise ValueError("n_workers only applies to thread or process mode")

    problem = {
        "bounds": FloatVar(lb=lower, ub=upper),
        "minmax": "min",
        "obj_func": objective,
        "log_to": None,
    }
    best = solver.solve(
        problem,
        seed=model.seed_,
        mode=model.mode,
        n_workers=model.n_workers,
        termination=deepcopy(model.termination),
    )
    if not np.isfinite(best.target.fitness):
        raise ValueError("Search failed to find a finite solution")
    model.search_curve_ = list(solver.history.list_global_best_fit)
    model.search_dim_ = len(lower)
    model.best_fitness_ = float(best.target.fitness)
    model.mode_ = solver.mode
    model.n_workers_ = solver.n_workers
    return np.array(best.solution, dtype=np.float64, copy=True)


@dataclass(frozen=True)
class WeightLoss:
    """Picklable, stateless objective. No assignment to shared network weights."""

    net: Network
    data: tuple

    def __call__(self, candidate):
        data = tuple(torch.from_numpy(a) for a in self.data)
        return loss(self.net, torch.as_tensor(candidate, dtype=torch.float64), data).item()


class _Search(BaseKan):
    def __init__(
        self,
        hidden_layers=(4,),
        basis="spline",
        grid_size=5,
        optim="OriginalGWO",
        optim_params=None,
        bound=1.0,
        mode="single",
        n_workers=None,
        termination=None,
        random_state=None,
    ):
        self.hidden_layers = hidden_layers
        self.basis = basis
        self.grid_size = grid_size
        self.optim = optim
        self.optim_params = optim_params
        self.bound = bound
        self.mode = mode
        self.n_workers = n_workers
        self.termination = termination
        self.random_state = random_state

    def _train(self, train, validation, rng):
        positive("bound", self.bound)
        upper = np.full(self.n_parameters_, self.bound, dtype=float)
        best = minimize(self, WeightLoss(self.network_, tuple(a.numpy() for a in train)), -upper, upper)
        self.n_iter_ = len(self.search_curve_)
        return torch.from_numpy(best)


class MhaKanRegressor(Regression, _Search):
    """Use MEALPY to minimize standardized train MSE over all coefficients."""


class MhaKanClassifier(Classification, _Search):
    """Use MEALPY to minimize train cross entropy over all coefficients."""
