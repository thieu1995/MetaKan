import numpy as np
import pytest
import torch
from scipy.interpolate import BSpline
from sklearn.base import clone
from sklearn.datasets import load_iris

from metakan import KnotKanClassifier, KnotKanRegressor
from metakan._network import Spline
from metakan.knots import AdaptiveSpline


def test_scipy_reference():
    x = torch.linspace(-20, 20, 300, dtype=torch.float64).reshape(-1, 2)
    ratios = np.array([[0.5, 0.1, -1.0, 0.9], [3.0, -2.0, 0.7, -1.0]])
    spline = AdaptiveSpline(ratios)
    actual = spline(x).numpy()
    for i, t in enumerate(spline.knots):
        reference = BSpline(t, np.eye(len(t) - 4), 3)
        np.testing.assert_allclose(actual[:, i, :-1], reference(x[:, i].tanh().numpy()), atol=1e-14)
    torch.testing.assert_close(AdaptiveSpline(np.zeros_like(ratios))(x), Spline(5)(x))


@pytest.mark.parametrize("cls", [KnotKanRegressor, KnotKanClassifier])
def test_knots(cls):
    x, y = load_iris(return_X_y=True)
    model = cls(optim_params={"epoch": 1, "pop_size": 5}, random_state=8, grid_size=4).fit(x, y)
    assert model.grid_.shape == (4, 5)
    assert (np.diff(model.grid_) > 0).all()
    assert model.search_dim_ == 12
    assert model.score(x, y) > 0.9
    np.testing.assert_allclose(model.grid_, clone(model).fit(x, y).grid_)
