# Learn nonuniform grids

**KnotKanRegressor · KnotKanClassifier**

Convert interior grid nodes back to input units and mix P1 and cubic layers.

{download}`Download 06_knots.py <../../examples/06_knots.py>`

```bash
python examples/06_knots.py
```

```{literalinclude} ../../examples/06_knots.py
:language: python
```

## Reading the result

Only the first grid maps back to raw input units. Later grids describe hidden activations. Endpoint values of ±1 have no finite inverse under tanh.
