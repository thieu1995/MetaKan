import numpy as np
import torch

from metakan import KanRegressor
from metakan._network import Chebyshev


def test_chebyshev():
    z = torch.tensor([[-2.0, 0.0, 1.0]], dtype=torch.float64)
    expected = np.polynomial.chebyshev.chebvander(z.tanh().numpy(), 6)
    np.testing.assert_allclose(Chebyshev(6)(z), expected[..., 1:], atol=1e-14)
    x = np.linspace(-1, 1, 50)[:, None]
    y = np.sin(3 * x.ravel())
    model = KanRegressor(basis="chebyshev", epochs=80, random_state=12).fit(x, y)
    assert model.score(x, y) > 0.95
