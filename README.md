# MetaKan

![Version](https://img.shields.io/badge/version-0.0.1-00695c)
![Python](https://img.shields.io/badge/python-3.8%2B-3776AB?logo=python&logoColor=white)
[![CI](https://github.com/thieu1995/MetaKan/actions/workflows/ci.yml/badge.svg?branch=dev%2F0.0.1)](https://github.com/thieu1995/MetaKan/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-GPLv3-blue)](https://github.com/thieu1995/MetaKan/blob/dev/0.0.1/LICENSE)
[![scikit-learn](https://img.shields.io/badge/API-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

**MetaKan** trains Kolmogorov–Arnold networks for tabular regression and classification.
Each edge learns a function. With MEALPY you can optimize its coefficients, select entire
edges, move spline knots or tune a complete scikit-learn pipeline.

## 📦 Install

From a checkout of the development branch, run the following in a fresh Python environment.

```bash
git clone --branch dev/0.0.1 https://github.com/thieu1995/MetaKan.git
cd MetaKan
python -m pip install .
```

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
| `KnotKanRegressor` | `KnotKanClassifier` | MEALPY searches nonuniform cubic grids with an inner linear fit |

Choose `basis="spline"`, `"rbf"`, `"chebyshev"` or `"fourier"` for the first five rows.
The last two rows are additive models with one KAN layer. Use hidden layers for interactions.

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

- [Training, seeds and parallel execution](docs/training.md)
- [Estimator API](docs/api.md) · [Research and implementation notes](docs/research.md)
- [Regression and GridSearchCV](examples/regression.py) · [Classification and tuning](examples/classification.py)
- [Compare six methods](examples/compare.py) · [Parallel execution](examples/parallel.py)
- [Change log](ChangeLog.md) · [GPLv3](LICENSE)

## 🧪 Development

```bash
python -m pip install -e ".[test]" build
python -m pytest -q
python -m build
```

When reporting experiments, include the package version, data split, basis, grid size,
network widths, seeds, solver settings and total compute. See the [research notes](docs/research.md)
for primary references and differences from the published architectures.
