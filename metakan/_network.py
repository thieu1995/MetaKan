"""Functional CPU KAN. Each candidate owns its parameter tensor."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F


class Spline:
    """Uniform cubic B-splines with an additional SiLU residual per edge."""

    def __init__(self, size):
        self.size = size
        self.width = size + 4

    def splines(self, x):
        # Cardinal cubic splines have support [-2, 2] in knot units.
        u = (x.tanh().unsqueeze(-1) + 1) * (self.size / 2)
        centers = torch.arange(-1, self.size + 2, dtype=x.dtype)
        d = (u - centers).abs()
        return torch.where(d < 1, (4 - 6 * d.square() + 3 * d.pow(3)) / 6, (2 - d).relu().pow(3) / 6)

    def __call__(self, x):
        return torch.cat((self.splines(x), F.silu(x).unsqueeze(-1)), dim=-1)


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


class Legendre:
    """Legendre P1 through PG evaluated by the three-term recurrence."""

    def __init__(self, size):
        self.width = size

    def __call__(self, x):
        z = x.tanh()
        terms = [torch.ones_like(z), z]
        for n in range(2, self.width + 1):
            terms.append(((2 * n - 1) * z * terms[-1] - (n - 1) * terms[-2]) / n)
        return torch.stack(terms[1:], dim=-1)


class P1:
    """Piecewise linear nodal functions on a uniform or learned partition."""

    def __init__(self, size, grid=None):
        self.size = size
        self.width = size + 1
        self.grid = grid

    def __call__(self, x):
        grid = (
            torch.linspace(-1, 1, self.width, dtype=x.dtype)
            if self.grid is None
            else torch.from_numpy(self.grid)
        )
        ramps = (x.tanh().unsqueeze(-1) - grid[..., :-1]) / grid.diff()
        ramps = ramps.clamp(0, 1)
        return F.pad(ramps, (1, 0), value=1) - F.pad(ramps, (0, 1))


class ReLUBump:
    """ReLU-KAN bumps spanning four intervals (k=3)."""

    def __init__(self, size):
        self.size = size
        self.width = size + 3

    def __call__(self, x):
        u = (x.tanh().unsqueeze(-1) + 1) * (self.size / 2)
        left = torch.arange(-3, self.size, dtype=x.dtype)
        t = (u - left) / 4
        return (4 * t.relu() * (1 - t).relu()).square()


class BSRBF:
    """Learn independent spline and Gaussian coefficients with one SiLU residual."""

    def __init__(self, size):
        self.spline = Spline(size)
        self.gaussian = Gaussian(size)
        self.width = self.spline.width + self.gaussian.width - 1

    def __call__(self, x):
        return torch.cat((self.spline.splines(x), self.gaussian(x)), dim=-1)


class Wavelet:
    """Translated wavelets on a bounded grid with one spacing per scale."""

    def __init__(self, size):
        self.size = size
        self.width = size + 1

    def __call__(self, x):
        centers = torch.linspace(-1, 1, self.width, dtype=x.dtype)
        t = (x.tanh().unsqueeze(-1) - centers) * (self.size / 2)
        return self.carrier(t) * torch.exp(-0.5 * t.square())


class MexicanHat(Wavelet):
    def carrier(self, t):
        return 2 * (t.square() - 1) / (3**0.5 * torch.pi**0.25)


class Morlet(Wavelet):
    def carrier(self, t):
        return torch.cos(5 * t)


class GaussianDerivative(Wavelet):
    def carrier(self, t):
        return t


BASES = {
    "mexican_hat": MexicanHat,
    "morlet": Morlet,
    "dog": GaussianDerivative,
    "bsrbf": BSRBF,
    "relu": ReLUBump,
    "p1": P1,
    "spline": Spline,
    "rbf": Gaussian,
    "chebyshev": Chebyshev,
    "fourier": Fourier,
    "legendre": Legendre,
}


@dataclass(frozen=True)
class Network:
    widths: tuple
    basis: object

    @property
    def bases(self):
        if isinstance(self.basis, tuple):
            return self.basis
        return (self.basis,) * (len(self.widths) - 1)

    @property
    def shapes(self):
        return [(out, inp, b.width) for inp, out, b in zip(self.widths, self.widths[1:], self.bases)]

    @property
    def n_params(self):
        return sum(out * (inp * width + 1) for out, inp, width in self.shapes)

    def initialize(self, rng):
        weights = []
        for out, inp, width in self.shapes:
            coeff = rng.normal(0, 0.5 / inp**0.5, size=out * inp * width)
            weights.extend((torch.from_numpy(coeff), torch.zeros(out, dtype=torch.float64)))
        return torch.cat(weights)

    @property
    def hidden_size(self):
        return sum(out * (inp * width + 1) for out, inp, width in self.shapes[:-1])

    def design(self, x, hidden):
        """Expand the last layer's inputs after applying all hidden KAN layers."""
        offset = 0
        for basis, (out, inp, width) in zip(self.bases, self.shapes[:-1]):
            stop = offset + out * inp * width
            weights = hidden[offset:stop].view(out, inp * width)
            x = F.linear(basis(x).flatten(1), weights, hidden[stop : stop + out])
            offset = stop + out
        return self.bases[-1](x).flatten(1)

    def __call__(self, x, params):
        out = self.widths[-1]
        offset = self.hidden_size
        design = self.design(x, params[:offset])
        return F.linear(design, params[offset:-out].view(out, -1), params[-out:])


def loss(net, params, data):
    x, y = data
    output = net(x, params)
    if y.dtype == torch.long:
        return F.cross_entropy(output, y)
    return F.mse_loss(output.flatten(), y)
