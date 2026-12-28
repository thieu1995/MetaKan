# MetaKAN examples

Install with `python -m pip install .` at the repository root, then run
`python examples/01_gradient.py`. Each file is self-contained and uses synthetic
data or datasets bundled with scikit-learn. The small budgets keep the examples
quick. For a first experiment, change one setting and reuse the split seed.

| Start here | Class or topic | What you will learn |
|---|---|---|
| [Start with Adam](01_gradient.py) | KanRegressor · KanClassifier | Use a single spline for a smooth curve, then learn a multiclass model with early stopping. |
| [Fit all coefficients with MEALPY](02_population.py) | MhaKanRegressor · MhaKanClassifier | Train with grey wolves for regression and particles for classification. |
| [Refine a population solution](03_hybrid.py) | HybridKanRegressor · HybridKanClassifier | Control the MEALPY and Adam budgets separately and compare training losses. |
| [Identify useful edges](04_pruning.py) | PrunedKanRegressor · PrunedKanClassifier | Inspect a feature mask for an additive regressor and a connection mask for a classifier. |
| [Move basis functions](05_geometry.py) | GeometryKanRegressor · GeometryKanClassifier | Inspect shifts, scales and the fixed-geometry control. |
| [Learn nonuniform grids](06_knots.py) | KnotKanRegressor · KnotKanClassifier | Convert interior grid nodes back to input units and mix P1 and cubic layers. |
| [Preprocess inside a pipeline](07_transform.py) | DataTransformer | Fit reversible transforms and keep cross-validation folds independent. |
| [Tune a complete pipeline](classification.py) | MhaKanTuner | Select a basis, layer width and resolution using stratified cross-validation. |
| [Compare six training methods](compare.py) | MhaKanComparator | Evaluate named estimators on paired folds and initialization seeds. |
| [Search all basis choices](regression.py) | GridSearchCV | Choose a basis by RMSE on a synthetic regression problem. |
| [Run sequential and parallel search](parallel.py) | MEALPY modes | Compare seeded population evaluation modes in a standalone script. |
| [Combine edge families](mixed_layers.py) | Mixed layers | Compare both estimator type and basis order within one grid. |
| [Study depth and pretraining](deep_search.py) | Controlled experiment | Separate the contribution of hidden layers from the effect of optimizing geometry. |
| [Compare on Diabetes and Wine](paired_cv.py) | Paired CV | Use real tabular data and the same outer folds for all three models. |

See the [API guide](../docs/api.md) for all parameters and [training guide](../docs/training.md)
for splits and reproducibility. The [research notes](../docs/research.md) explain the adaptations.
