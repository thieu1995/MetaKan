# 🧪 Training and evaluation

## Keep the test set separate

1. Reserve an untouched test set before fitting any transformer. Stratify classification
   splits when class counts allow it. Split by time or group for dependent observations.
2. On the remaining data, compare configurations with `cross_val_score`, `GridSearchCV`
   or `MhaKanTuner`. Put every learned transform in the pipeline being evaluated.
3. Refit the chosen configuration. Both search tools refit by default in the examples.
   Use the held-out test once. If you have no test set, place the whole search inside
   an outer CV loop to estimate performance.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score, StratifiedKFold
from metakan import KanClassifier, MhaKanTuner

X, y = load_iris(return_X_y=True)
inner = MhaKanTuner(
    KanClassifier(epochs=30), {"grid_size": [3, 5, 7], "basis": ["rbf", "spline"]},
    cv=3, scoring="f1_macro", random_state=8,
    optim_params={"epoch": 2, "pop_size": 5},
)
outer = StratifiedKFold(5, shuffle=True, random_state=5)
scores = cross_val_score(inner, X, y, cv=outer, scoring="f1_macro", error_score="raise")
print(scores.mean(), scores.std())
```

### Internal validation

Adam, hybrid and pruning classes optionally make a random holdout within each
`fit`. For classification this split is stratified. Each class needs enough examples.
Feature and regression target standardization use only the inner training rows.
Search sees only those rows. Adam checks validation loss after each epoch and
compares to the initial parameters. It restores the lowest-loss checkpoint, including
epoch zero if needed. Pruning subsequently scores masks on training rows. The
validation history describes the dense checkpoint before pruning.

GeometryKAN and KnotKAN use the same split and training-only scaling.
When `validation_fraction > 0`, only training rows enter pretraining and the
ridge or logistic solve. The holdout ranks geometry candidates and the fixed-grid
control. It never sets the pretraining duration. When the fraction is zero,
the objective uses the training rows. Inspect `selected_fitness_` for the
winning loss. Measure generalization on separate rows in either case.

An upstream pipeline transformer has already seen the complete outer training fold
when this internal split occurs. To isolate preprocessing from validation, leave
`validation_fraction=0` and select `epochs` or `pretrain_epochs` by CV over the complete pipeline.
For grouped or chronological data, also disable the internal random split and pass
an appropriate splitter such as `GroupKFold` or `TimeSeriesSplit` to the search.
With `validation_fraction > 0` the final refit still reserves validation rows.

### Losses and model selection

Regression minimizes MSE on standardized targets. Classification minimizes
cross entropy with one output per class, including for binary tasks. Geometry and
knot models refit a regularized linear model at every evaluation. Training losses
are useful for diagnosing convergence. Use a held-out score in the units of
interest to compare models. For instance, sklearn's `neg_mean_absolute_error`
returns a negative score. Negate it to report MAE. Compare models on paired
folds and seeds and record runtime as well as iteration counts.

## Randomness and workers

MetaKan derives a seed from a local NumPy generator and passes it to the internal
split and MEALPY. Initial coefficients and minibatch permutations also use the
local generator. There is no global call to `torch.manual_seed` or `np.random.seed`.
The tuner and comparator fill unset `random_state` parameters on clones. When
supplying a shuffled CV splitter, set its own seed too. The helpers materialize
all splits once per fit. Time-based termination, custom solvers, different library
versions and different CPU math libraries can affect reproducibility.

| `mode` | Behavior | `n_workers` |
|---|---|---|
| `single` | Sequential. A solver may apply updates immediately | Leave unset |
| `swarm` | Sequential population evaluation with deferred updates in supporting solvers | Leave unset |
| `thread` | Evaluate candidates with a thread pool | Set explicitly, e.g. 2 |
| `process` | Evaluate pickled objectives in child processes | Set explicitly, e.g. 2 |

`OriginalGWO` supports these modes. `OriginalPSO` rejects thread/process requests
in MetaKan because MEALPY marks it as sequential. Algorithm-specific updates can
differ between single and swarm. The [parallel example](../examples/parallel.py)
checks swarm, thread and process predictions with a fixed GWO configuration.

- Use `if __name__ == "__main__":` around process-mode entry points. Run a script
  with importable classes and functions. MEALPY 3.1 requires two or more explicit
  process workers and reserves one CPU core.
- Candidate evaluation reads arrays and uses private parameters. Process workers
  must receive the dataset and network description. Small tasks can run faster
  with one worker. MEALPY may display a progress bar during fitting.
- Parallelize either the outer CV loop or the inner search. When parallelizing
  candidates, use `n_jobs=1` in the outer loop. For CPU numerical libraries try
  `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` before launching
  Python. MetaKan leaves process-wide thread settings unchanged.
- Start with a small network and a small population. For a rough budget, multiply
  candidates by folds and inner training cost. Some solvers evaluate extra
  candidates during initialization or each iteration. For large networks, try
  pruning, geometry search or hyperparameter tuning before full weight search.
