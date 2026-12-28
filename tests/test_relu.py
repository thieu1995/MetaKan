import torch

from metakan._network import ReLUBump


def test_bump_support_and_normalization():
    x = torch.linspace(-1, 1, 9, dtype=torch.float64).atanh()[:, None]
    values = ReLUBump(8)(x)
    assert values.shape == (9, 1, 11)
    assert (values > 0).sum(-1).eq(3).all()
    torch.testing.assert_close(
        values[4, 0, 3:8], torch.tensor([0.0, 0.5625, 1.0, 0.5625, 0.0], dtype=x.dtype)
    )
