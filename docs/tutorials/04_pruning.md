# Identify useful edges

**PrunedKanRegressor · PrunedKanClassifier**

Inspect a feature mask for an additive regressor and a connection mask for a classifier.

{download}`Download 04_pruning.py <../../examples/04_pruning.py>`

```bash
python examples/04_pruning.py
```

```{literalinclude} ../../examples/04_pruning.py
:language: python
```

## Reading the result

Try changing `penalty`. The algorithm keeps the dense model when every sampled mask has a worse penalized objective. A zeroed edge still occupies space in the dense tensor.
