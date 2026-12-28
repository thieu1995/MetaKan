import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from metakan import HybridKanClassifier, HybridKanRegressor


@pytest.mark.parametrize("basis", ["spline", "rbf", "chebyshev", "fourier"])
def test_hybrid_refines(basis):
    x = np.linspace(-1, 1, 100)[:, None]
    y = np.sin(2 * x.ravel())
    model = HybridKanRegressor(basis=basis, hidden_layers=(), random_state=8,
                               optim_params={"epoch": 2, "pop_size": 5}, epochs=50).fit(x, y)
    assert model.loss_curve_[-1] < model.best_fitness_
    assert model.n_iter_ == 50 and len(model.search_curve_) == 2


def test_validation_never_drives_search():
    x = np.arange(120).reshape(-1, 2)
    y = x[:, 1].astype(float)
    model = HybridKanRegressor(validation_fraction=0.2, random_state=8, patience=3,
                               optim_params={"epoch": 2, "pop_size": 5}).fit(x, y)
    _, val = train_test_split(np.arange(len(y)), test_size=0.2, random_state=model.seed_)
    y[val] += 1000
    other = clone(model).fit(x, y)
    assert model.search_curve_ == other.search_curve_
    assert model.validation_curve_ != other.validation_curve_
    assert other.n_iter_ < other.epochs


def test_hybrid_classifier():
    x = np.arange(120).reshape(-1, 2)
    y = np.where(x[:, 0] > 45, "high", "low")
    model = HybridKanClassifier(validation_fraction=0.2, random_state=8, epochs=20,
                                optim_params={"epoch": 2, "pop_size": 5}).fit(x, y)
    assert model.score(x, y) > 0.9
    assert len(model.validation_curve_) == 20
