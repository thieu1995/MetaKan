import numpy as np
import torch

from metakan import KanRegressor
from metakan._network import Gaussian


def test_rbf():
    values = Gaussian(2)(torch.zeros(1, 1))
    np.testing.assert_allclose(values.numpy().ravel(), [np.exp(-1), 1, np.exp(-1), 0])
    x = np.linspace(-1, 1, 50)[:, None]
    y = np.sin(3 * x.ravel())
    model = KanRegressor(basis="rbf", epochs=80, random_state=12).fit(x, y)
    assert model.score(x, y) > 0.95
