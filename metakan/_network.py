"""Functional CPU KAN. Each candidate owns its parameter tensor."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F


class Spline:
    """Uniform cubic B-splines with an additional SiLU residual per edge."""

    def __init__(self, size):
        self.size = size
        self.width = size + 4

    def __call__(self, x):
        # Cardinal cubic splines have support [-2, 2] in knot units.
        u = (x.tanh().unsqueeze(-1) + 1) * (self.size / 2)
        centers = torch.arange(-1, self.size + 2, dtype=x.dtype)
        d = (u - centers).abs()
        local = torch.where(d < 1, (4 - 6*d.square() + 3*d.pow(3)) / 6,
                            (2 - d).relu().pow(3) / 6)
        return torch.cat((local, F.silu(x).unsqueeze(-1)), dim=-1)


class Gaussian:
    """FastKAN-style radial basis with spacing-scaled Gaussian widths."""

    def __init__(self, size):
        self.size = size
        self.width = size + 2

    def __call__(self, x):
        centers = torch.linspace(-1, 1, self.size + 1, dtype=x.dtype)
        z = (x.tanh().unsqueeze(-1) - centers) * (self.size / 2)
        return torch.cat((torch.exp(-z.square()), F.silu(x).unsqueeze(-1)), dim=-1)


class Chebyshev:
    """Chebyshev polynomials T1 through T_size. Bias supplies T0."""

    def __init__(self, size):
        self.width = size

    def __call__(self, x):
        z = x.tanh()
        terms = [torch.ones_like(z), z]
        for _ in range(2, self.width + 1):
            terms.append(2 * z * terms[-1] - terms[-2])
        return torch.stack(terms[1:], dim=-1)


class Fourier:
    """Truncated real Fourier series in radians."""

    def __init__(self, size):
        self.size = size
        self.width = 2 * size

    def __call__(self, x):
        phase = x.unsqueeze(-1) * torch.arange(1, self.size + 1, dtype=x.dtype)
        return torch.cat((phase.sin(), phase.cos()), dim=-1)


BASES = {"spline": Spline, "rbf": Gaussian, "chebyshev": Chebyshev, "fourier": Fourier}


@dataclass(frozen=True)
class Network:
    widths: tuple
    basis: object

    @property
    def shapes(self):
        return [(out, inp, self.basis.width) for inp, out in zip(self.widths, self.widths[1:])]

    @property
    def n_params(self):
        return sum(out * (inp * width + 1) for out, inp, width in self.shapes)

    def initialize(self, rng):
        weights = []
        for out, inp, width in self.shapes:
            coeff = rng.normal(0, 0.5 / inp**0.5, size=out * inp * width)
            weights.extend((torch.from_numpy(coeff), torch.zeros(out, dtype=torch.float64)))
        return torch.cat(weights)

    def __call__(self, x, params):
        offset = 0
        for out, inp, width in self.shapes:
            stop = offset + out * inp * width
            weights = params[offset:stop].view(out, inp * width)
            x = F.linear(self.basis(x).flatten(1), weights, params[stop:stop + out])
            offset = stop + out
        return x


def loss(net, params, data):
    x, y = data
    output = net(x, params)
    if y.dtype == torch.long:
        return F.cross_entropy(output, y)
    return F.mse_loss(output.flatten(), y)
