import numpy as np
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.utils.estimator_checks import check_estimator

from metakan import DataTransformer, KanRegressor, MhaKanComparator


def test_transformer():
    check_estimator(DataTransformer())
    x = np.arange(60).reshape(-1, 2)
    scaler = DataTransformer(("robust", "minmax"), [{}, {"feature_range": (-1, 1)}])
    scaled = scaler.fit_transform(x)
    np.testing.assert_allclose(scaler.inverse_transform(scaled), x, atol=1e-12)


def test_comparator():
    x = np.arange(60).reshape(-1, 2)
    y = np.sin(x[:, 0])
    estimator = make_pipeline(DataTransformer("robust"), KanRegressor(epochs=5))
    models = {"first": estimator, "second": clone(estimator)}
    result = MhaKanComparator(models, cv=2, n_trials=2, random_state=10).fit(x, y)
    assert result.scores_["first"].shape == (2, 2)
    np.testing.assert_array_equal(result.scores_["first"], result.scores_["second"])
    assert result.scores_["first"][0, 0] != result.scores_["first"][1, 0]
    assert not hasattr(estimator[0], "pipeline_")
