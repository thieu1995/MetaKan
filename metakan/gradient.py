"""Adam training with local shuffling and optional validation checkpointing."""

import torch

from ._base import BaseKan, Classification, Regression, positive, positive_int
from ._network import loss


def adam(model, params, train, validation, rng):
    positive_int("epochs", model.epochs)
    positive("learning_rate", model.learning_rate)
    if model.batch_size is not None:
        positive_int("batch_size", model.batch_size)
    if model.patience is not None:
        positive_int("patience", model.patience)
        if validation is None:
            raise ValueError("patience requires a positive validation_fraction")
    params = params.clone().requires_grad_()
    optimizer = torch.optim.Adam([params], lr=model.learning_rate)
    net = model.network_
    n = len(train[0])
    size = model.batch_size or n
    model.loss_curve_ = []
    model.validation_curve_ = []
    best = params.detach().clone()
    best_loss = float("inf")
    model.best_epoch_ = 0
    if validation is not None:
        best_loss = loss(net, best, validation).item()
    for epoch in range(1, model.epochs + 1):
        order = rng.permutation(n) if size < n else None
        for start in range(0, n, size):
            batch = train if order is None else tuple(a[order[start : start + size]] for a in train)
            optimizer.zero_grad()
            loss(net, params, batch).backward()
            optimizer.step()
        with torch.no_grad():
            current = loss(net, params, train)
            if not torch.isfinite(current):
                raise ValueError("Training diverged. Try a smaller learning_rate")
            model.loss_curve_.append(current.item())
            if validation is None:
                model.best_epoch_ = epoch
                continue
            score = loss(net, params, validation).item()
            model.validation_curve_.append(score)
            if score < best_loss:
                best_loss = score
                best = params.detach().clone()
                model.best_epoch_ = epoch
            elif model.patience and epoch - model.best_epoch_ >= model.patience:
                break
    model.n_iter_ = len(model.loss_curve_)
    return params.detach() if validation is None else best


class _Gradient(BaseKan):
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
    ):
        self.hidden_layers = hidden_layers
        self.basis = basis
        self.grid_size = grid_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.random_state = random_state

    def _train(self, train, validation, rng):
        return adam(self, self.network_.initialize(rng), train, validation, rng)


class KanRegressor(Regression, _Gradient):
    """Fit a KAN by minimizing standardized squared error with Adam."""


class KanClassifier(Classification, _Gradient):
    """Fit a KAN by minimizing multiclass cross entropy with Adam."""
