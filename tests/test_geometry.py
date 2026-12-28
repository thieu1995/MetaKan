import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.metrics import log_loss

from metakan import GeometryKanClassifier, GeometryKanRegressor

PARAMS = {"random_state": 7, "optim_params": {"epoch": 1, "pop_size": 5}}


@pytest.mark.parametrize("basis", ["spline", "rbf", "chebyshev", "fourier"])
def test_geometry(basis):
    x = np.random.default_rng(42).uniform(-1, 1, size=(100, 2))
    y = np.sin(x[:, 0]) + x[:, 1] ** 2
    model = GeometryKanRegressor(basis=basis, **PARAMS).fit(x, y)
    assert model.search_dim_ == 4 < model.n_parameters_
    assert model.score(x, y) > 0.96
    assert np.all(model.scale_ > 0)
    assert 1 - model.score(x, y) == pytest.approx(model.best_fitness_)
    np.testing.assert_allclose(clone(model).fit(x, y).predict(x), model.predict(x))


@pytest.mark.parametrize("n", [100, 150])
def test_logistic(n):
    x, y = load_iris(return_X_y=True)
    model = GeometryKanClassifier(**PARAMS).fit(x[:n], y[:n])
    assert model.score(x[:n], y[:n]) > 0.94
    assert log_loss(y[:n], model.predict_proba(x[:n])) == pytest.approx(model.best_fitness_)
