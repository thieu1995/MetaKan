# Compare six training methods

**MhaKanComparator**

Evaluate named estimators on paired folds and initialization seeds.

{download}`Download compare.py <../../examples/compare.py>`

```bash
python examples/compare.py
```

```{literalinclude} ../../examples/compare.py
:language: python
```

## Reading the result

Look at each trial and fold in `scores_`. The comparison chooses a name. Fit that model separately before reporting test performance.
