# 📖 From KAN papers to optimization problems

## What an edge represents

[Liu et al., KAN](https://arxiv.org/abs/2404.19756) replace scalar connections with
learnable functions. In MetaKan, layer output j is

```text
y[j] = bias[j] + sum_i sum_k coefficient[j,i,k] * basis[k](x[i])
```

Functions on edges from one input share basis evaluations. They have separate
coefficients. The implementation evaluates a batch of basis functions once and uses
one matrix multiplication per layer. Coefficients and node biases are stored in a
flat vector. There is no separate activation after the sum. The
[Awesome-KAN catalogue](https://github.com/mintisan/awesome-kan) guided the
selection of edge families for dense tabular data. The links below point to
the papers and implementations behind each choice.

| Family and inspiration | MetaKan implementation for grid size G | Coefficients per edge |
|---|---|---|
| [Spline KAN](https://arxiv.org/abs/2404.19756) | Uniform cubic B-splines on tanh(x) in [-1, 1] plus SiLU(x) | G + 4 |
| [Li, FastKAN](https://arxiv.org/abs/2405.06721) | G + 1 Gaussian centers at spacing h = 2/G, responses exp(-((tanh(x)-center)/h)²), plus SiLU(x) | G + 2 |
| [Sidharth et al., Chebyshev KAN](https://arxiv.org/abs/2405.07200) | T1 through TG on tanh(x) by recurrence. The node bias supplies the constant term | G |
| [Fourier edges in Bagrow and Bongard, Appendix B](https://arxiv.org/pdf/2506.03302) | sin(kx) and cos(kx), k = 1…G, fundamental frequency one radian per input unit | 2G |
| [Legendre, TorchKAN](https://github.com/1ssb/torchkan) | `legendre` evaluates P1 through PG on tanh(x) by recurrence. The bias supplies P0 | G |
| [P1-KAN](https://arxiv.org/abs/2410.03801) | `p1` uses continuous piecewise linear interpolation on tanh(x). The basis values sum to one on the entire grid | G + 1 |
| [ReLU-KAN](https://arxiv.org/abs/2406.02075) | `relu` uses overlapping bumps spanning four intervals. Each bump is [4 ReLU(t) ReLU(1−t)]² for its local coordinate t | G + 3 |
| [BSRBF-KAN](https://arxiv.org/abs/2406.11173) | `bsrbf` concatenates cubic splines and Gaussians and shares a single SiLU residual | 2G + 5 |
| [Wav-KAN, Table II](https://arxiv.org/html/2405.12832v1) | `mexican_hat`, `morlet` and `dog` each translate one wavelet across a grid on tanh(x) | G + 1 |

These are adaptations for a common training API. For example, the RBF implementation
uses bounded inputs in place of layer normalization, and the Fourier implementation
uses a single output head. The default spline grid stays fixed during Adam training.
This release omits symbolic substitution, sequential grid refinement and multi-exit heads.

The wavelet bank uses t = (tanh(x) − center) / h and h = 2/G. Its shared
Gaussian envelope exp(−t²/2) multiplies 2(t²−1)/(√3 π^(1/4)), cos(5t), or t,
respectively. Individual translations and scales stay fixed. GeometryKAN can
shift and scale each input before the entire expansion. ReLU bump endpoints
also stay fixed. BSRBF uses separate weights for the two expansions. Treat
these choices as basis-level adaptations. Image, graph and temporal architectures
in the catalogue require their own input and evaluation protocols.

## Where to spend a population search budget

Consider layer widths 10 → 8 → 1 and G = 5. There are 88 edges and 9 biases.
With cubic splines a direct search has **801 variables**. Three complementary choices
reduce the dimension. All rows here use the same hidden width.

| Method | Search dimension | Inner computation |
|---|---:|---|
| Direct or hybrid | 801 | Evaluate the candidate network. Hybrid runs Adam once after selection |
| Pruned | 88 | Hold Adam's coefficients fixed, apply one binary decision per edge |
| Geometry | 36 | Shift and scale 10 inputs and 8 hidden values, then refit the last layer |
| Knots | 72 | Construct 18 ordered grids with four free ratios each, then refit the last layer |

**Pruning.** A continuous candidate in [0,1] maps to one keep bit per edge at
threshold 0.5. The objective adds `penalty × kept_edges / total_edges` to training loss.
All coefficients of a dropped edge, including its residual, become zero. Biases stay
intact. MetaKan compares the selected mask to the dense model. A sparse mask can
simplify interpretation. The current dense matrix evaluation still costs the same.

**Geometry.** Each feature uses `(x - shift) × exp(log_scale)` before basis expansion.
For fixed hidden coefficients and geometry, regression is linear in the output coefficients. This
separation draws on [Golub and Pereyra's variable projection method](https://doi.org/10.1088/0266-5611/19/2/201).
MetaKan uses ridge regularization inside the fit and ranks candidates by unpenalized
training or validation MSE. Classification uses a related nested logistic fit with cross entropy
for ranking. Its inner solver is iterative.

**Knots.** For each feature we append a zero to G−1 log ratios, exponentiate and
normalize the positive lengths to sum to two. Their cumulative sum starting from
−1 gives a strictly ordered grid ending at 1. Three exterior knots on either side
extend the boundary spacing for cubic Cox–de Boor evaluation. Different inputs
have different grids. All outputs sharing an input reuse that grid. Linear P1
edges interpolate directly between adjacent nodes on the same ordered grid.
See [the SciPy reference tests](https://github.com/thieu1995/MetaKan/blob/main/tests/test_knots.py) and the
[deep-layer study](deep-search.md).

**Hyperparameters.** [PSO applied to temporal KANs](https://www.scitepress.org/Papers/2025/132431/132431.pdf)
illustrates population search over model configurations. Here `MhaKanTuner` searches
a discrete grid of sklearn parameters on fixed CV folds. The edge mask, nested
geometry and knot search procedures above are design choices for this library.

## Small reproducible experiment

Run `python examples/compare.py` after installation. The script uses the unscaled
scikit-learn Diabetes inputs, reserves 25% with seed 42, then compares additive
spline models on three shuffled folds (seed 7) and two paired initialization seeds.
G = 5, Adam uses 100 epochs and OriginalGWO uses 3 iterations with 8 agents.
The following values come from a local CPU run with Python 3.8.20, PyTorch 2.4.1,
scikit-learn 1.3.2 and MEALPY 3.1.0.

| Method | Mean validation MAE | SD over six scores |
|---|---:|---:|
| Adam | 48.930 | 2.646 |
| Direct | 68.544 | 5.200 |
| Hybrid | 49.372 | 2.765 |
| Pruned | 48.930 | 2.646 |
| Geometry | 50.381 | 3.041 |
| Knots | 49.517 | 3.191 |

Adam and pruning tied at the displayed precision. The selected Adam model achieved
41.051 MAE on the held-out rows. The tiny search budget is particularly restrictive
for direct coefficient search. Methods have different per-candidate costs. The folds
overlap and the SD is descriptive. These results cover one dataset and do not
establish a general ranking or a comparison against MLPs.
