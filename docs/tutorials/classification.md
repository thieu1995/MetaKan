# Tune a complete pipeline

**MhaKanTuner**

Select a basis, layer width and resolution using stratified cross-validation.

{download}`Download classification.py <../../examples/classification.py>`

```bash
python examples/classification.py
```

```{literalinclude} ../../examples/classification.py
:language: python
```

## Reading the result

`best_score_` summarizes inner validation. `score` evaluates the refitted pipeline using the chosen scorer. Set aside the test rows before search.
