import numpy as np
import pytest
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.datasets import load_iris
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metakan import KanClassifier, KanRegressor, MhaKanTuner


def test_tuner_pipeline():
    x, y = load_iris(return_X_y=True)
    estimator = make_pipeline(StandardScaler(), KanClassifier(epochs=6))
    tuner = MhaKanTuner(
        estimator,
        {"kanclassifier__basis": ["rbf", "spline"], "kanclassifier__grid_size": [3, 5]},
        cv=2,
        optim_params={"epoch": 1, "pop_size": 5},
        random_state=8,
    )
    assert is_classifier(tuner)
    tuner.fit(x, y)
    assert not hasattr(estimator[0], "mean_")
    assert tuner.best_estimator_[-1].n_train_ == len(x)
    assert tuner.best_score_ == pytest.approx(cross_val_score(tuner.best_estimator_, x, y, cv=2).mean())
    assert (
        tuner.best_params_ == clone(tuner).set_params(mode="thread", n_workers=2).fit(x, y).best_params_
    )
    np.testing.assert_array_equal(tuner.classes_[tuner.predict_proba(x).argmax(1)], tuner.predict(x))


def test_tuner_groups():
    x = np.arange(60).reshape(-1, 2)
    y = np.sin(x[:, 0])
    groups = np.repeat(np.arange(6), 5)
    tuner = MhaKanTuner(
        KanRegressor(epochs=2),
        {"hidden_layers": [(), (2,)]},
        scoring="neg_mean_squared_error",
        cv=GroupKFold(2),
        optim_params={"epoch": 1, "pop_size": 5},
        random_state=7,
    )
    assert is_regressor(tuner)
    assert not hasattr(tuner, "predict_proba")
    tuner.fit(x, y, groups=groups)
    assert tuner.score(x, y) == pytest.approx(-np.mean((y - tuner.predict(x)) ** 2))
    assert tuner.best_score_ < 0
