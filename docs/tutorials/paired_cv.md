# Compare on Diabetes and Wine

**Paired CV**

Use real tabular data and the same outer folds for all three models.

{download}`Download paired_cv.py <../../examples/paired_cv.py>`

```bash
python examples/paired_cv.py
```

```{literalinclude} ../../examples/paired_cv.py
:language: python
```

## Reading the result

Lower values are better for both losses. Compare spread across folds alongside the mean.
