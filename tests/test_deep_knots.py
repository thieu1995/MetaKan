import os

import numpy as np
import pytest
import torch
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.metrics import log_loss
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline

from metakan import DataTransformer, GeometryKanRegressor, KnotKanClassifier, KnotKanRegressor
from metakan._network import Network, Spline
from metakan.knots import KnotLoss

OPTIONS = {"random_state": 5, "grid_size": 4, "optim_params": {"epoch": 1, "pop_size": 5}}


def test_deep_knots_use_all_blocks():
    x = np.random.default_rng(42).normal(size=(80, 2))
    y = x[:, 0] * x[:, 1]
    net = Network((2, 4, 3, 1), Spline(4))
    weights = net.initialize(np.random.default_rng(8))
    hidden = weights[: net.hidden_size].numpy()
    objective = KnotLoss(net, (x, y), 0.1, hidden)
    assert objective.block_sizes == [6, 12, 9]
    reference = np.zeros(27)
    original = net.design(torch.from_numpy(x), torch.from_numpy(hidden))
    for start in [0, 6, 18]:
        candidate = reference.copy()
        candidate[start] = 0.7
        altered, fitted = objective.solve(candidate)
        design = altered.design(torch.from_numpy(x), torch.from_numpy(hidden))
        assert not torch.allclose(design, original)
        np.testing.assert_array_equal(fitted[: net.hidden_size], hidden)
        assert not np.isclose(objective(reference), objective(candidate), atol=1e-10, rtol=1e-9)


def test_knot_classifier():
    x, y = load_iris(return_X_y=True)
    model = KnotKanClassifier(hidden_layers=(4, 3), **OPTIONS).fit(x, y)
    assert model.search_dim_ == 33
    assert [g.shape for g in model.grids_] == [(4, 5), (4, 5), (3, 5)]
    for grid in model.grids_:
        assert (np.diff(grid) > 0).all()
        assert np.all(grid[:, 0] == -1) and np.all(grid[:, -1] == 1)
    assert log_loss(y, model.predict_proba(x)) == pytest.approx(model.selected_fitness_)
    assert model.selected_fitness_ <= model.reference_fitness_
    assert model.score(x, y) > 0.9
    model.set_params(hidden_layers=()).fit(x, y)
    assert len(model.grids_) == 1 and model.pretrain_curve_ == []
    assert not hasattr(model, "reference_fitness_")


@pytest.mark.parametrize("cls", [KnotKanRegressor, GeometryKanRegressor])
def test_depth_search(cls):
    x = np.random.default_rng(12).uniform(-1, 1, (140, 2))
    y = x[:, 0] * x[:, 1]
    pipe = make_pipeline(DataTransformer(), cls(**OPTIONS))
    grid = GridSearchCV(
        pipe, {cls.__name__.lower() + "__hidden_layers": [(), (5, 3)]}, cv=2, error_score="raise"
    )
    grid.fit(x, y)
    assert grid.best_estimator_[-1].hidden_layers == (5, 3)
    assert grid.best_score_ > 0.7


@pytest.mark.skipif((os.cpu_count() or 1) < 3, reason="MEALPY reserves one core")
@pytest.mark.parametrize("cls", [KnotKanRegressor, GeometryKanRegressor])
def test_deep_process(cls):
    x = np.random.default_rng(9).normal(size=(50, 2))
    y = x[:, 0] * x[:, 1]
    model = cls(hidden_layers=(3, 2), mode="swarm", pretrain_epochs=3, **OPTIONS).fit(x, y)
    other = clone(model).set_params(mode="process", n_workers=2).fit(x, y)
    np.testing.assert_allclose(model.search_curve_, other.search_curve_)
    np.testing.assert_allclose(model.predict(x), other.predict(x))


@pytest.mark.parametrize("cls", [KnotKanRegressor, GeometryKanRegressor])
def test_control_and_validation_isolation(cls):
    from sklearn.model_selection import train_test_split

    x = np.random.default_rng(42).normal(size=(120, 2))
    y = x[:, 0] * x[:, 1]
    model = cls(hidden_layers=(4, 3), validation_fraction=0.25, **OPTIONS).fit(x, y)
    control = clone(model).set_params(optim=None).fit(x, y)
    assert control.n_iter_ == 0
    assert control.selected_fitness_ == pytest.approx(model.reference_fitness_)
    train, val = train_test_split(np.arange(len(y)), test_size=0.25, random_state=model.seed_)
    score = np.mean((model.predict(x[val]) - y[val]) ** 2) / np.var(y[train])
    assert score == pytest.approx(model.selected_fitness_)
    y[val] += 500
    other = clone(control).fit(x, y)
    torch.testing.assert_close(control.params_, other.params_)
    assert other.selected_fitness_ > control.selected_fitness_
