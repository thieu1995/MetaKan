# Move basis functions

**GeometryKanRegressor · GeometryKanClassifier**

Inspect shifts, scales and the fixed-geometry control.

{download}`Download 05_geometry.py <../../examples/05_geometry.py>`

```bash
python examples/05_geometry.py
```

```{literalinclude} ../../examples/05_geometry.py
:language: python
```

## Reading the result

An all-zero shift and unit scale mean the identity transform. The `reference_fitness_` comparison explains why that can be the best choice.
