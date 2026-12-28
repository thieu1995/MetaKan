import numpy as np
import torch

from metakan import KanRegressor
from metakan._network import Fourier


def test_fourier():
    z = torch.tensor([[0.0, 1.0, 2.0]], dtype=torch.float64)
    torch.testing.assert_close(Fourier(4)(z), Fourier(4)(z + 2 * np.pi))
    assert Fourier(4)(z).shape == (1, 3, 8)
    x = np.linspace(-1, 1, 50)[:, None]
    y = np.sin(3 * x.ravel())
    model = KanRegressor(basis="fourier", epochs=80, random_state=12).fit(x, y)
    assert model.score(x, y) > 0.95
