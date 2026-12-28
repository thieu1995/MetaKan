import torch

from metakan._network import BSRBF, Gaussian, Spline


def test_bsrbf_has_one_residual():
    x = torch.linspace(-1, 1, 24).view(8, 3)
    combined = BSRBF(5)(x)
    assert combined.shape == (8, 3, 15)
    torch.testing.assert_close(combined[..., :8], Spline(5)(x)[..., :-1])
    torch.testing.assert_close(combined[..., 8:], Gaussian(5)(x))
