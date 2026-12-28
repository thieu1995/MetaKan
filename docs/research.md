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
flat vector. There is no separate activation after the sum.

| Family and inspiration | MetaKan implementation for grid size G | Coefficients per edge |
|---|---|---|
| [Spline KAN](https://arxiv.org/abs/2404.19756) | Uniform cubic B-splines on tanh(x) in [-1, 1] plus SiLU(x) | G + 4 |
| [Li, FastKAN](https://arxiv.org/abs/2405.06721) | G + 1 Gaussian centers at spacing h = 2/G, responses exp(-((tanh(x)-center)/h)²), plus SiLU(x) | G + 2 |
| [Sidharth et al., Chebyshev KAN](https://arxiv.org/abs/2405.07200) | T1 through TG on tanh(x) by recurrence. The node bias supplies the constant term | G |
| [Fourier edges in Bagrow and Bongard, Appendix B](https://arxiv.org/pdf/2506.03302) | sin(kx) and cos(kx), k = 1…G, fundamental frequency one radian per input unit | 2G |

These are adaptations for a common training API. For example, the RBF implementation
uses bounded inputs in place of layer normalization, and the Fourier implementation
uses a single output head. The default spline grid stays fixed during Adam training.
This release omits symbolic substitution, sequential grid refinement and multi-exit heads.

## Where to spend a population search budget

Consider layer widths 10 → 8 → 1 and G = 5. There are 88 edges and 9 biases.
With cubic splines a direct search has **801 variables**. Three complementary choices
reduce the dimension. The last two also restrict the model to additive functions.

| Method | Search dimension | Inner computation |
|---|---:|---|
| Direct or hybrid | 801 | Evaluate the candidate network. Hybrid runs Adam once after selection |
| Pruned | 88 | Hold Adam's coefficients fixed, apply one binary decision per edge |
| Geometry | 20 | Fit one layer after shifting and scaling each input |
| Knots | 40 | Fit one layer after constructing ordered cubic grids |

**Pruning.** A continuous candidate in [0,1] maps to one keep bit per edge at
threshold 0.5. The objective adds `penalty × kept_edges / total_edges` to training loss.
All coefficients of a dropped edge, including its residual, become zero. Biases stay
intact. MetaKan compares the selected mask to the dense model. A sparse mask can
simplify interpretation. The current dense matrix evaluation still costs the same.

**Geometry.** Each feature uses `(x - shift) × exp(log_scale)` before basis expansion.
For regression the design matrix is linear in all remaining coefficients. This
separation draws on [Golub and Pereyra's variable projection method](https://doi.org/10.1088/0266-5611/19/2/201).
MetaKan uses ridge regularization inside the fit and ranks candidates by unpenalized
training MSE. Classification uses a related nested logistic fit with cross entropy
for ranking. Its inner solver is iterative.

**Knots.** For each feature we append a zero to G−1 log ratios, exponentiate and
normalize the positive lengths to sum to two. Their cumulative sum starting from
−1 gives a strictly ordered grid ending at 1. Three exterior knots on either side
extend the boundary spacing for cubic Cox–de Boor evaluation. Different inputs
have different grids. All outputs sharing an input reuse that grid. See
[the SciPy reference tests](../tests/test_knots.py).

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
