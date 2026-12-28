# MetaKAN

Train Kolmogorov–Arnold networks with scikit-learn, PyTorch and MEALPY.
Each connection learns a function. You can optimize its coefficients, change
the position of its basis functions or remove the whole connection.

## Fit your first classifier

Install the package in a Python 3.8+ environment.

```bash
python -m pip install metakan
```

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from metakan import KanClassifier

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, random_state=7
)
model = KanClassifier(hidden_layers=(6,), epochs=60, random_state=7)
model.fit(X_train, y_train)
print(model.predict(X_test[:3]))
print(model.evaluate(X_test, y_test))
```

Start with [the first tutorial](tutorials/01_gradient.md) to interpret predictions
and validation checkpoints. Each tutorial includes a complete downloadable script.

## Choose a method

| If you want to… | Try |
|---|---|
| Establish a baseline | [Adam](tutorials/01_gradient.md) |
| Fit parameters without gradients | [MEALPY](tutorials/02_population.md) |
| Improve a population solution with Adam | [Hybrid training](tutorials/03_hybrid.md) |
| Inspect retained functions | [Edge pruning](tutorials/04_pruning.md) |
| Search fewer parameters | [Geometry](tutorials/05_geometry.md) or [knots](tutorials/06_knots.md) |
| Select hyperparameters | [Pipeline tuning](tutorials/classification.md) |

```{toctree}
:caption: Hands-on tutorials
:maxdepth: 1
:hidden:

tutorials/01_gradient
tutorials/02_population
tutorials/03_hybrid
tutorials/04_pruning
tutorials/05_geometry
tutorials/06_knots
tutorials/07_transform
```

```{toctree}
:caption: Model selection and experiments
:maxdepth: 1
:hidden:

tutorials/classification
tutorials/compare
tutorials/regression
tutorials/parallel
tutorials/mixed_layers
tutorials/deep_search
tutorials/paired_cv
```

```{toctree}
:caption: Reference
:maxdepth: 1
:hidden:

api
training
research
deep-search
project
```
