import numpy as np
import pytest
from sklearn.base import clone

from metakan import PrunedKanClassifier, PrunedKanRegressor


@pytest.mark.parametrize("cls", [PrunedKanClassifier, PrunedKanRegressor])
@pytest.mark.parametrize("basis", ["spline", "rbf", "chebyshev", "fourier"])
def test_whole_edges(cls, basis):
    x = np.random.default_rng(42).normal(size=(50, 3))
    y = x[:, 1] > 0 if cls is PrunedKanClassifier else x[:, 1]
    model = cls(
        hidden_layers=(3,),
        basis=basis,
        epochs=10,
        random_state=2,
        optim_params={"epoch": 2, "pop_size": 5},
        penalty=10,
    ).fit(x, y)
    assert model.search_dim_ == (15 if cls is PrunedKanClassifier else 12)
    assert model.n_active_edges_ < model.search_dim_ < model.n_parameters_
    assert model.selected_fitness_ <= model.dense_fitness_
    p = e = 0
    for out, inp, width in model.network_.shapes:
        n = out * inp
        coeff = model.params_[p : p + n * width].numpy().reshape(n, width)
        np.testing.assert_array_equal(np.any(coeff != 0, axis=1), model.edge_mask_[e : e + n])
        p += n * width + out
        e += n
    np.testing.assert_array_equal(model.predict(x), clone(model).fit(x, y).predict(x))
