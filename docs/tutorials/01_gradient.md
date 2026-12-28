# Start with Adam

**KanRegressor · KanClassifier**

Use a single spline for a smooth curve, then learn a multiclass model with early stopping.

{download}`Download 01_gradient.py <../../examples/01_gradient.py>`

```bash
python examples/01_gradient.py
```

```{literalinclude} ../../examples/01_gradient.py
:language: python
```

## Reading the result

Compare `best_epoch_` with `n_iter_`. The checkpoint can precede the last epoch. Match each probability to the corresponding entry in `classes_`.
