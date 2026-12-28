# Preprocess inside a pipeline

**DataTransformer**

Fit reversible transforms and keep cross-validation folds independent.

{download}`Download 07_transform.py <../../examples/07_transform.py>`

```bash
python examples/07_transform.py
```

```{literalinclude} ../../examples/07_transform.py
:language: python
```

## Reading the result

Use `inverse_transform` to inspect reconstructed inputs. A small nonzero error can arise from floating-point arithmetic.
