import numpy as np
import pytest
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.utils.estimator_checks import check_estimator

import metakan as mk


@pytest.mark.parametrize("cls", [mk.KanRegressor, mk.KanClassifier])
def test_sklearn_contract(cls):
    check_estimator(cls(epochs=35, random_state=0))


@pytest.mark.parametrize("name", [n for n in mk.__all__ if n.endswith(("Classifier", "Regressor"))])
def test_grid_all_models(name):
    model = getattr(mk, name)(random_state=0)
    if "epochs" in model.get_params():
        model.set_params(epochs=3)
    if "optim_params" in model.get_params():
        model.set_params(optim_params={"epoch": 1, "pop_size": 5})
    x, y = load_iris(return_X_y=True)
    if is_classifier(model):
        y = np.array(["a", "b", "c"])[y]
    else:
        assert is_regressor(model)
        y = x[:, 0] + x[:, 1]
        x = x[:, 2:]
    pipe = make_pipeline(mk.DataTransformer("robust"), clone(model))
    grid = GridSearchCV(pipe, {name.lower() + "__grid_size": [2, 3]}, cv=2, error_score="raise")
    grid.fit(x, y)
    assert grid.predict(x).shape == y.shape
    assert np.isfinite(grid.best_score_)
    assert not hasattr(model, "network_")
