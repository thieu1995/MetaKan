import os
import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

from metakan import MhaKanClassifier, MhaKanRegressor

X = np.arange(60).reshape(30, 2)
Y = np.sin(X[:, 0] / 10)
OPTIONS = dict(optim_params={"epoch": 2, "pop_size": 5}, random_state=0, hidden_layers=(2,))


@pytest.mark.parametrize("basis", ["spline", "rbf", "fourier", "chebyshev"])
@pytest.mark.parametrize("mode", ["single", "swarm", "thread"])
def test_repeat_and_objective(basis, mode):
    workers = 2 if mode == "thread" else None
    model = MhaKanRegressor(**OPTIONS, mode=mode, n_workers=workers, basis=basis).fit(X, Y)
    scores = list(model.search_curve_)
    output = model.predict(X)
    assert model.mode_ == mode and model.n_workers_ == workers
    assert model.search_dim_ == model.n_parameters_
    assert len(scores) == 2 and scores[-1] <= scores[0]
    assert np.mean((output - Y)**2) / Y.var() == pytest.approx(model.best_fitness_)
    np.testing.assert_array_equal(output, model.fit(X, Y).predict(X))
    assert scores == model.search_curve_
    assert not hasattr(clone(model), "params_")


def test_classification_cv():
    model = MhaKanClassifier(**OPTIONS, optim="OriginalPSO")
    y = np.where(Y > 0.6, "yes", "no")
    assert np.isfinite(cross_val_score(model, X, y, cv=2, error_score="raise")).all()
    model.fit(X, y)
    np.testing.assert_allclose(pickle.loads(pickle.dumps(model)).predict_proba(X).sum(1), 1)


@pytest.mark.parametrize("kwargs", [{"optim": "invalid"}, {"mode": "bad"},
                                    {"optim": "OriginalPSO", "mode": "thread"},
                                    {"n_workers": 2}, {"bound": 0}])
def test_bad_options(kwargs):
    with pytest.raises(ValueError):
        MhaKanClassifier(**OPTIONS, **kwargs).fit(X, Y > 0)


@pytest.mark.skipif((os.cpu_count() or 1) < 3, reason="MEALPY reserves one core")
def test_process_matches_swarm():
    config = dict(optim_params={"epoch": 1, "pop_size": 5}, random_state=42)
    serial = MhaKanRegressor(mode="swarm", **config).fit(X, Y)
    parallel = MhaKanRegressor(mode="process", n_workers=2, **config).fit(X, Y)
    assert parallel.mode_ == "process" and parallel.n_workers_ == 2
    np.testing.assert_allclose(serial.predict(X), parallel.predict(X))
