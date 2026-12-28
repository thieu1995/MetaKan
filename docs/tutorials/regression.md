# Search all basis choices

**GridSearchCV**

Choose a basis by RMSE on a synthetic regression problem.

{download}`Download regression.py <../../examples/regression.py>`

```bash
python examples/regression.py
```

```{literalinclude} ../../examples/regression.py
:language: python
```

## Reading the result

A larger negative RMSE means a smaller error. Negate the score to report RMSE in target units.
