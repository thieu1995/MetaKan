import numpy as np
import pytest
import torch

from metakan import (
    GeometryKanRegressor,
    HybridKanRegressor,
    KanRegressor,
    MhaKanRegressor,
    PrunedKanRegressor,
)
from metakan._network import BASES, Legendre


def test_legendre_reference():
    z = torch.linspace(-3, 3, 24, dtype=torch.float64).view(8, 3)
    ref = np.polynomial.legendre.legvander(z.tanh().numpy(), 8)
    np.testing.assert_allclose(Legendre(8)(z), ref[..., 1:], atol=1e-14)


@pytest.mark.parametrize(
    "cls", [KanRegressor, GeometryKanRegressor, HybridKanRegressor, MhaKanRegressor, PrunedKanRegressor]
)
def test_mixed_shapes(cls):
    x = np.random.default_rng(42).normal(size=(30, 2))
    model = cls(
        hidden_layers=(4, 3), basis=("legendre", "spline", "fourier"), grid_size=3, random_state=8
    )
    if "optim_params" in model.get_params():
        model.set_params(optim_params={"epoch": 1, "pop_size": 5})
    model.fit(x, x[:, 0] * x[:, 1])
    assert model.network_.shapes == [(4, 2, 3), (3, 4, 7), (1, 3, 6)]
    assert model.n_parameters_ == model.params_.numel() == 134
    assert np.isfinite(model.predict(x)).all()


@pytest.mark.parametrize("name", sorted(BASES))
def test_basis_gradients_and_deep_search(name):
    z = torch.tensor([[-0.71, 0.13], [0.83, 1.21]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(BASES[name](4), z)
    x = np.random.default_rng(42).normal(size=(50, 2))
    model = GeometryKanRegressor(
        hidden_layers=(4, 3),
        basis=name,
        random_state=9,
        pretrain_epochs=3,
        optim_params={"epoch": 1, "pop_size": 5},
    )
    model.fit(x, np.sin(x[:, 0]))
    assert np.isfinite(model.predict(x)).all()


@pytest.mark.parametrize("bad", [(), ("legendre",), ("rbf", "missing")])
def test_invalid_basis_list(bad):
    with pytest.raises(ValueError, match="basis"):
        KanRegressor(basis=bad).fit([[1], [2]], [1, 2])
