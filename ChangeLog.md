# Change log

## 0.0.1 · 28 December 2026 · Initial release

### 🔬 Deep geometry and mixed layers

- Extended both GeometryKAN and KnotKAN predictors to arbitrary hidden widths.
  Their default `hidden_layers=()` preserves the additive setup.
- Added full-batch Adam pretraining, seeded random hidden features at zero epochs,
  optional validation ranking, and `optim=None` for a matched fixed-grid control.
  Deep searches retain this control when it has a lower loss.
- Added layer-wise shifts, scales and grids. The singular fitted attributes
  continue to expose the input layer.
- Added Legendre, P1, ReLU bump, BSRBF and three wavelet bases. Added per-layer
  basis selection and nonuniform linear interpolation for KnotKAN.
- Added a depth and pretraining experiment, a mixed-layer classification example, paired CV on Diabetes and Wine
  and tests covering hidden features, solver isolation, CV and numerical references.

### 🧠 Networks

- Added CPU, double-precision KAN layers with independent learned edge functions,
  optional hidden layers, scalar regression and binary or multiclass logits.
- Implemented uniform cubic B-splines with SiLU residuals, Gaussian RBFs,
  Chebyshev recurrence and real Fourier series.
- Added nonuniform cubic grids with positive interval lengths, per-input knots
  and a Cox–de Boor evaluator checked against SciPy.

### 🧬 Training

- Added `KanRegressor` and `KanClassifier` with Adam, minibatches, optional
  validation, patience and restoration of the best checkpoint.
- Added `MhaKanRegressor` and `MhaKanClassifier` for bounded full-vector MEALPY
  optimization with configurable solvers, termination and fitness history.
- Added `HybridKanRegressor` and `HybridKanClassifier` to initialize Adam from
  a population search and record training and search histories separately.
- Added `PrunedKanRegressor` and `PrunedKanClassifier` for structured edge masks
  with a density penalty and a dense fallback.
- Added `GeometryKanRegressor` and `GeometryKanClassifier` to search shifts and
  log-scales. Added `KnotKanRegressor` and `KnotKanClassifier` to search knot
  spacings. Both families use ridge or logistic regression for the inner fit.

### 🔎 Model selection and evaluation

- Added `MhaKanTuner` with fixed folds, discrete choices, sklearn scoring,
  group support and automatic refitting.
- Added `MhaKanComparator` with shared splits, paired seeds and per-trial scores.
- Added `DataTransformer` with five reversible scaling methods.
- Integrated PerMetrics evaluation, classifier probability output and label
  decoding. Added pipeline, cloning, cross-validation and grid search examples.

### 🛠 Reproducibility and packaging

- Isolated training and validation preprocessing. Added local RNGs, fresh solvers
  per fit and four MEALPY execution modes. Process payloads use NumPy arrays.
- Declared Python 3.8+ and package dependencies in `pyproject.toml`.
  Added wheel and source builds, GitHub Actions CI and tests for fold isolation,
  seeds, process execution, serialization and numerical behavior.
- Documented the research basis, departures from published models, a paired
  comparison on Diabetes and limits of the initial CPU implementation.

### 📚 Documentation and distribution

- Added 14 runnable tutorials covering all 15 public classes. The Sphinx site
  renders the Python files directly and includes downloads and research links.
- Added Read the Docs configuration, MIT license and a validated CITATION.cff.
- Added CI for Python 3.8 through 3.14 and tag-based GitHub releases with an
  offline documentation archive. PyPI receives the same checked wheel and sdist.
