import pickle

import numpy as np
import pytest
import torch
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

from metakan import GeometryKanClassifier, GeometryKanRegressor, KanRegressor

CONFIG = {"random_state": 7, "hidden_layers": (5, 3), "optim_params": {"epoch": 2, "pop_size": 5}}


@pytest.mark.parametrize("basis", ["spline", "rbf", "chebyshev", "fourier"])
def test_deep_geometry(basis):
    x = np.random.default_rng(42).uniform(-1, 1, (140, 2))
    y = x[:, 0] * x[:, 1]
    model = GeometryKanRegressor(basis=basis, **CONFIG).fit(x, y)
    assert model.search_dim_ == 2 * (2 + 5 + 3)
    assert model.params_.numel() == model.n_parameters_
    assert [s.size for s in model.shifts_] == [2, 5, 3]
    assert all((s > 0).all() for s in model.scales_)
    assert model.selected_fitness_ <= model.reference_fitness_
    assert 1 - model.score(x, y) == pytest.approx(model.selected_fitness_)
    assert model.score(x, y) > 0.8
    warm = KanRegressor(basis=basis, hidden_layers=(5, 3), random_state=7, epochs=40).fit(x, y)
    n = model.network_.hidden_size
    torch.testing.assert_close(warm.params_[:n], model.params_[:n])
    assert model.pretrain_curve_ == warm.loss_curve_
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(x), model.predict(x))


@pytest.mark.parametrize("n", [100, 150])
def test_deep_classifier_validation(n):
    x, y = load_iris(return_X_y=True)
    x, y = x[:n], y[:n].astype(str)
    model = GeometryKanClassifier(validation_fraction=0.2, **CONFIG).fit(x, y)
    train, val = train_test_split(np.arange(n), stratify=y, test_size=0.2, random_state=model.seed_)
    np.testing.assert_allclose(model.scaler_.mean_, x[train].mean(axis=0))
    assert log_loss(y[val], model.predict_proba(x[val])) == pytest.approx(model.selected_fitness_)
    other = clone(model).set_params(mode="thread", n_workers=2).fit(x, y)
    np.testing.assert_allclose(other.predict_proba(x), model.predict_proba(x))


@pytest.mark.parametrize("bad", [-1, 1.5, True])
def test_bad_epochs(bad):
    with pytest.raises(ValueError, match="pretrain_epochs"):
        GeometryKanRegressor(pretrain_epochs=bad, **CONFIG).fit([[1], [2]], [1, 2])
