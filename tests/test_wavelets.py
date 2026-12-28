import numpy as np
import torch

from metakan._network import GaussianDerivative, MexicanHat, Morlet


def test_wavelet_reference():
    x = torch.linspace(-3, 3, 19, dtype=torch.float64).view(-1, 1)
    t = (np.tanh(x.numpy()) - np.linspace(-1, 1, 7)) * 3
    window = np.exp(-0.5 * t**2)
    for cls, carrier in [
        (MexicanHat, 2 * (t**2 - 1) / (np.sqrt(3) * np.pi**0.25)),
        (Morlet, np.cos(5 * t)),
        (GaussianDerivative, t),
    ]:
        np.testing.assert_allclose(cls(6)(x)[:, 0], window * carrier, atol=1e-14)
