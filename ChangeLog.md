# Change log

## 0.0.1 · Initial release candidate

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
