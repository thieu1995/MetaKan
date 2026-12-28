import pickle

import numpy as np
import pytest
import torch
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metakan import KanClassifier, KanRegressor
from metakan._network import Spline


def test_spline():
    x = torch.linspace(-5, 5, 120, dtype=torch.float64).view(-1, 1)
    values = Spline(5)(x)
    assert values.shape == (120, 1, 9)
    assert torch.all(values[..., :-1] >= 0)
    torch.testing.assert_close(values[..., :-1].sum(-1), torch.ones_like(x))
    assert torch.autograd.gradcheck(Spline(5), torch.randn(4, 2, dtype=x.dtype, requires_grad=True))


def test_fit_regression():
    x = np.linspace(-2, 2, 100)[:, None]
    y = np.sin(x.ravel() * 2) + 35
    model = KanRegressor(hidden_layers=(), grid_size=9, epochs=250, random_state=5)
    with pytest.raises(NotFittedError):
        model.predict(x)
    model.fit(x, y)
    assert model.score(x, y) > 0.99
    assert model.evaluate(x, y)["RMSE"] < 0.1
    assert model.n_parameters_ == 14
    assert pickle.loads(pickle.dumps(model)).score(x, y) == model.score(x, y)


def test_validation_and_seed():
    x = np.arange(120).reshape(-1, 2)
    y = x[:, 1] ** 2
    state = torch.random.get_rng_state()
    model = KanRegressor(epochs=16, validation_fraction=0.25, patience=3,
                         random_state=0, batch_size=10).fit(x, y)
    train, val = train_test_split(np.arange(len(y)), test_size=0.25, random_state=model.seed_)
    np.testing.assert_allclose(model.scaler_.mean_, x[train].mean(axis=0))
    np.testing.assert_allclose(model.target_scaler_.mean_, y[train].mean())
    assert model.n_validation_ == len(val)
    other = clone(model).fit(x, y)
    assert model.loss_curve_ == other.loss_curve_
    torch.testing.assert_close(model.params_, other.params_)
    assert torch.equal(state, torch.random.get_rng_state())


def test_pipeline_grid_and_labels():
    x, y = load_iris(return_X_y=True)
    y = np.array(["c", "a", "b"])[y]
    pipe = make_pipeline(StandardScaler(), KanClassifier(random_state=7, epochs=35))
    search = GridSearchCV(pipe, {"kanclassifier__grid_size": [3, 5]}, cv=3, error_score="raise")
    search.fit(x, y)
    assert search.best_score_ > 0.85
    np.testing.assert_allclose(search.predict_proba(x).sum(axis=1), 1)
    model = search.best_estimator_[-1]
    assert model.evaluate(search.best_estimator_[0].transform(x), y)["AS"] > 0.9


@pytest.mark.parametrize("kwargs", [{"epochs": 0}, {"grid_size": -1}, {"basis": "unknown"},
                                    {"patience": 3}, {"hidden_layers": (0,)}])
def test_bad_options(kwargs):
    with pytest.raises(ValueError):
        KanRegressor(**kwargs).fit([[1], [2]], [1, 2])
