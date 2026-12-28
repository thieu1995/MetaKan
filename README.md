# MetaKAN

[![PyPI](https://img.shields.io/pypi/v/metakan)](https://pypi.org/project/metakan/)
[![Documentation](https://readthedocs.org/projects/metakan/badge/?version=latest)](https://metakan.readthedocs.io/en/latest/)
![Version](https://img.shields.io/badge/version-0.0.1-00695c)
![Python](https://img.shields.io/badge/python-3.8%2B-3776AB?logo=python&logoColor=white)
[![CI](https://github.com/thieu1995/MetaKan/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/thieu1995/MetaKan/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/thieu1995/MetaKan/blob/main/LICENSE)
[![scikit-learn](https://img.shields.io/badge/API-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

**MetaKAN** trains Kolmogorov–Arnold networks for tabular regression and classification.
Each edge learns a function. With MEALPY you can optimize its coefficients, select entire
edges, move spline knots or tune a complete scikit-learn pipeline.

## 📦 Install

Install from PyPI in a fresh Python environment.

```bash
python -m pip install metakan
```

[Read the documentation](https://metakan.readthedocs.io/en/latest/) or
[start with the first downloadable example](https://metakan.readthedocs.io/en/latest/tutorials/01_gradient.html).
The [examples directory](https://github.com/thieu1995/MetaKan/blob/main/examples/README.md) maps each estimator to a complete script.

This version uses CPU PyTorch, NumPy, SciPy, scikit-learn, MEALPY and PerMetrics.
It supports dense numeric inputs, single-target regression, binary classification and
multiclass classification. Encode categorical inputs and impute missing values first.

## 🚀 Learn a spline grid

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from metakan import KnotKanClassifier

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
model = KnotKanClassifier(
    grid_size=4, optim="OriginalGWO",
    optim_params={"epoch": 5, "pop_size": 10}, random_state=42
)
model.fit(X_train, y_train)
print(model.grid_)                  # one ordered grid per input
print(model.search_dim_)            # 4 features × 3 interval ratios
print(model.evaluate(X_test, y_test))
```

## 🧭 Choose a training method

| Regression | Classification | What is learned |
|---|---|---|
| `KanRegressor` | `KanClassifier` | Adam fits every coefficient and bias |
| `MhaKanRegressor` | `MhaKanClassifier` | MEALPY searches all coefficients and biases |
| `HybridKanRegressor` | `HybridKanClassifier` | MEALPY initializes the weights, Adam refines them |
| `PrunedKanRegressor` | `PrunedKanClassifier` | Adam fits a network, MEALPY selects whole edges |
| `GeometryKanRegressor` | `GeometryKanClassifier` | MEALPY searches shifts and scales with an inner linear fit |
| `KnotKanRegressor` | `KnotKanClassifier` | MEALPY adjusts linear or cubic grids at each layer and refits the output |

## 🧩 Learn interactions across layers

GeometryKAN and KnotKAN default to additive models. Set `hidden_layers=(6, 4)`
for two hidden layers. Adam first learns the hidden coefficients. MEALPY then
changes the edge geometry at every layer with those coefficients held fixed.
Each candidate gets a fresh ridge or logistic output fit.

```python
from metakan import GeometryKanRegressor, KnotKanRegressor

geometry = GeometryKanRegressor(
    hidden_layers=(6, 4), basis=("legendre", "relu", "rbf"),
    validation_fraction=0.2, pretrain_epochs=40, random_state=7,
)
knots = KnotKanRegressor(
    hidden_layers=(6, 4), basis=("p1", "spline", "p1"),
    grid_size=4, validation_fraction=0.2, random_state=7,
)
```

Use one basis name for all layers, or one name per layer including the output.
The first five methods support `spline`, `p1`, `rbf`, `bsrbf`, `chebyshev`,
`legendre`, `fourier`, `relu`, `mexican_hat`, `morlet` and `dog`.
KnotKAN supports `spline` and `p1`. See [the deep search study](https://github.com/thieu1995/MetaKan/blob/main/docs/deep-search.md)
for the fixed-grid control and results across three splits.

## 🔬 Cross-validation and pipelines

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from metakan import DataTransformer, HybridKanRegressor

X, y = load_diabetes(return_X_y=True, scaled=False)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=7)
pipe = Pipeline([
    ("transform", DataTransformer("power")),
    ("kan", HybridKanRegressor(
        hidden_layers=(4,), random_state=7,
        optim_params={"epoch": 3, "pop_size": 8}
    )),
])
search = GridSearchCV(pipe, {"kan__basis": ["spline", "rbf"]},
                      cv=3, scoring="neg_mean_absolute_error")
search.fit(X_train, y_train)
print(search.best_params_, -search.score(X_test, y_test))
```

For larger grids, `MhaKanTuner` samples configurations using MEALPY. Use
`MhaKanComparator` for repeated comparisons with paired folds and seeds.
Keep the final test rows separate until selection is complete.

## 📚 Guides and examples

- [Training, seeds and parallel execution](https://github.com/thieu1995/MetaKan/blob/main/docs/training.md)
- [Estimator API](https://github.com/thieu1995/MetaKan/blob/main/docs/api.md) · [Research and implementation notes](https://github.com/thieu1995/MetaKan/blob/main/docs/research.md)
- [Regression and GridSearchCV](https://github.com/thieu1995/MetaKan/blob/main/examples/regression.py) · [Classification and tuning](https://github.com/thieu1995/MetaKan/blob/main/examples/classification.py)
- [Compare six methods](https://github.com/thieu1995/MetaKan/blob/main/examples/compare.py) · [Parallel execution](https://github.com/thieu1995/MetaKan/blob/main/examples/parallel.py)
- [Depth and pretraining](https://github.com/thieu1995/MetaKan/blob/main/examples/deep_search.py) · [Mixed-layer classification](https://github.com/thieu1995/MetaKan/blob/main/examples/mixed_layers.py)
- [Paired cross-validation on Diabetes and Wine](https://github.com/thieu1995/MetaKan/blob/main/examples/paired_cv.py)
- [Change log](https://github.com/thieu1995/MetaKan/blob/main/ChangeLog.md) · [MIT](https://github.com/thieu1995/MetaKan/blob/main/LICENSE)

## 📖 Citation

If you use MetaKAN in research, cite the [software release](https://github.com/thieu1995/MetaKan/blob/main/CITATION.cff).

```bibtex
@software{metakan2026,
  author  = {Van Thieu, Nguyen},
  title   = {{MetaKAN}: A Metaheuristic-Powered Framework for Hyperparameter Optimization of Kolmogorov–Arnold Networks},
  year    = {2026},
  version = {0.0.1},
  url     = {https://github.com/thieu1995/MetaKan/releases/tag/v0.0.1}
}
```

## 🧪 Development

Clone the [repository](https://github.com/thieu1995/MetaKan) and run these commands
from the repository root. Building the docs locally requires Python 3.12.



```bash
python -m pip install -e ".[test]" build
python -m pytest -q
python -m build
python -m pip install -r docs/requirements.txt
python -m sphinx -n -W -b html docs docs/_build/html
```

When reporting experiments, include the package version, data split, basis, grid size,
network widths, seeds, solver settings and total compute. See the [research notes](https://github.com/thieu1995/MetaKan/blob/main/docs/research.md)
for primary references and differences from the published architectures.
