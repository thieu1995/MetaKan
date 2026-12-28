import numpy as np
import pytest
import torch

from metakan import KnotKanRegressor
from metakan._network import P1
from metakan.knots import ordered_grid


def test_nodal_interpolation():
    grid = ordered_grid(np.array([[0.7, 0.1, -0.5], [0.2, 0.4, 0.8]]))
    x = torch.linspace(-10, 10, 80, dtype=torch.float64).reshape(-1, 2)
    values = P1(4, grid)(x).numpy()
    coeff = np.arange(5) ** 2
    for i, knots in enumerate(grid):
        expected = np.interp(x[:, i].tanh().numpy(), knots, coeff)
        np.testing.assert_allclose(values[:, i] @ coeff, expected, atol=1e-14)
    np.testing.assert_allclose(values.sum(axis=-1), 1)


def test_mixed_knots():
    x = np.random.default_rng(42).uniform(-1, 1, (80, 2))
    y = x[:, 0] * x[:, 1]
    model = KnotKanRegressor(
        basis=("p1", "spline", "p1"),
        hidden_layers=(5, 3),
        optim_params={"epoch": 1, "pop_size": 5},
        random_state=5,
    )
    model.fit(x, y)
    assert model.search_dim_ == 40
    assert model.network_.shapes == [(5, 2, 6), (3, 5, 9), (1, 3, 6)]
    assert 1 - model.score(x, y) == pytest.approx(model.selected_fitness_)
    with pytest.raises(ValueError, match="only spline and p1"):
        model.set_params(basis="fourier").fit(x, y)
