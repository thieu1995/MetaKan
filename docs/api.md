# 🧰 API reference · 0.0.1

Import every public class directly from `metakan`. Constructor arguments are
scikit-learn parameters. Use `get_params`, `set_params` and `sklearn.base.clone`
for configuration. Each call to `fit(X, y)` starts a new model.

## Predictors

Each row names two distinct classes with the same constructor options.
An empty tuple for `hidden_layers` gives an additive model.

| Regressor / Classifier | Defaults | Options below |
|---|---|---|
| `KanRegressor` / `KanClassifier` | `hidden_layers=(8,)` | Network, Adam |
| `MhaKanRegressor` / `MhaKanClassifier` | `hidden_layers=(4,)` | Network, search, bound |
| `HybridKanRegressor` / `HybridKanClassifier` | `hidden_layers=(4,)` | Network, search, bound, Adam |
| `PrunedKanRegressor` / `PrunedKanClassifier` | `hidden_layers=(8,), penalty=0.01` | Network, Adam, search |
| `GeometryKanRegressor` / `GeometryKanClassifier` | `hidden_layers=(), alpha=0.1` | Network, search, bound, pretraining |
| `KnotKanRegressor` / `KnotKanClassifier` | `hidden_layers=(), alpha=0.1` | Linear or cubic network, search, bound, pretraining |

**Network.** `basis="spline"` also accepts `"p1"`, `"rbf"`, `"bsrbf"`, `"chebyshev"`,
`"legendre"`, `"fourier"`, `"relu"`, `"mexican_hat"`, `"morlet"` and `"dog"`.
Use a tuple of length `len(hidden_layers) + 1` to choose each layer separately.
KnotKAN only accepts `"p1"` and `"spline"`, including mixtures of the two.
`grid_size=5` sets the number of grid intervals, polynomial degree or harmonic
count. It must be positive and at least two for knot search. `hidden_layers`
is a sequence of positive widths. The [research notes](research.md) give the
exact basis definitions and parameter counts.

**Pretraining.** GeometryKAN and KnotKAN use `pretrain_epochs=40` full-batch Adam
updates at `learning_rate=0.03` when hidden layers exist. Zero freezes the seeded
random hidden coefficients. With `hidden_layers=()` pretraining is skipped.
`validation_fraction=0.0` ranks candidates on training rows. A positive fraction
reserves rows exclusively for ranking. Use `optim=None` for the fixed-geometry
control with the same output solve. In this case `search_dim_` and `n_iter_`
are zero, `search_curve_` is empty and `best_fitness_` is absent.

**Adam.** `epochs=100`, `learning_rate=0.03` and `batch_size=None` use full batches.
A positive smaller batch size enables shuffling each epoch. With
`validation_fraction=0.0` all rows are used for training. A fraction in (0,1)
enables best-checkpoint restoration. `patience=None` runs every epoch. A positive
patience stops after that many epochs without validation improvement.

**Search.** `optim="OriginalGWO"` takes a MEALPY class name. `optim_params=None`
starts with `{"epoch": 20, "pop_size": 20}`. Passing a dictionary overrides
individual entries and can supply solver-specific settings. `mode="single"`,
`n_workers=None` and `termination=None` are forwarded to a fresh solver.
For example, `termination={"max_epoch": 5}` caps a longer run. See
[execution modes](training.md) and [MEALPY](https://github.com/thieu1995/mealpy).

**Bounds and penalties.** `bound=1.0` sets the symmetric interval [−bound, bound]
for each coefficient and bias, each shift and log-scale, or each log interval ratio.
Adam refinement is unconstrained. Geometry and knot bounds are capped at 10.
Positive `alpha` controls ridge or logistic regularization. `penalty` must be
nonnegative and weights the fraction of active edges for pruning.

**Seeds.** Every predictor and model selection helper takes `random_state=None`.
Pass a nonnegative integer for repeated experiments.

### Methods and fitted attributes

| Name | Meaning |
|---|---|
| `predict(X)` | One value or original class label per row |
| `predict_proba(X)` | Classifiers only. Columns follow `classes_` |
| `score(X, y)` | R² for regression or accuracy for classification |
| `evaluate(X, y, metrics=None)` | [PerMetrics](https://github.com/thieu1995/permetrics) dictionary. Defaults to RMSE, MAE, R2 or AS and macro-F1S. Pass a list like `["MAE", "RMSE"]`. Classification metrics receive discrete labels |
| `scaler_`, `target_scaler_` | Fitted feature standardization and regression-only target standardization |
| `seed_`, `n_train_`, `n_validation_` | Derived split/search seed and row counts |
| `params_`, `n_parameters_` | Flat CPU tensor and number of coefficients and biases, excluding geometry and masks |
| `loss_curve_`, `validation_curve_`, `best_epoch_` | Adam losses per epoch and selected epoch. Zero means the initial checkpoint |
| `n_iter_` | MEALPY iterations for geometry, knots and direct search. Adam epochs for the other predictors |
| `search_dim_`, `search_curve_`, `best_fitness_` | Search dimension, best-so-far losses and minimum search loss before any refinement or dense fallback |
| `mode_`, `n_workers_` | Effective MEALPY settings |
| `edge_mask_`, `n_active_edges_` | Pruned model decisions ordered by layer, output and input |
| `dense_fitness_`, `selected_fitness_` | Penalized loss before and after mask selection |
| `pretrain_curve_` | Training losses from the temporary full network, one per pretraining epoch |
| `reference_fitness_`, `selected_fitness_` | Deep fixed-geometry loss and final loss. Shallow search reports only the latter |
| `shifts_`, `scales_` | GeometryKAN tuples of arrays, one per layer. `shift_` and `scale_` refer to the first layer |
| `grids_` | KnotKAN tuple of grids, each shaped (layer input width, grid_size + 1) on the tanh domain. `grid_` refers to the first layer |

## Helpers

### DataTransformer(scaling_methods=("standard",), list_dict_paras=None)

Use a method name or ordered sequence of `"standard"`, `"minmax"`, `"maxabs"`,
`"robust"` and `"power"`. Pass one parameter dictionary per step.
Supports `fit`, `transform`, `fit_transform` and `inverse_transform`.

```python
from metakan import DataTransformer
transformer = DataTransformer(("robust", "minmax"), [{}, {"feature_range": (-1, 1)}])
```

### MhaKanTuner(estimator, param_grid, cv=3, scoring=None, ...)

Also accepts the search parameters above and `random_state`. Pass a nonempty
dictionary of parameter names to sequences. A continuous coordinate in [0,1]
selects an equal-width bin in each sequence. Repeated configurations are possible.
Each evaluation maximizes one scikit-learn score by minimizing its negative.
`fit(X, y, groups=None)` saves `best_params_`, `best_score_`, `best_estimator_`,
`n_splits_` and search attributes. `predict` and classifier probabilities delegate
to the refitted estimator. `score` uses the configured scorer. For a small grid,
`GridSearchCV` evaluates every combination exactly once per fold.

### MhaKanComparator(estimators, cv=3, scoring=None, n_trials=1, random_state=None)

Pass a mapping from display names to estimators of the same task.
`fit(X, y, groups=None)` stores `seeds_`, `scores_` (one trials × folds array
per name), `mean_scores_` and `best_name_`. Fit the selected configuration
separately before testing. Both helpers preserve explicit estimator seeds.
Leave them at `None` for distinct, paired seeds across trials.
