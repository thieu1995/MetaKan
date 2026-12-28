# Study depth and pretraining

**Controlled experiment**

Separate the contribution of hidden layers from the effect of optimizing geometry.

{download}`Download deep_search.py <../../examples/deep_search.py>`

```bash
python examples/deep_search.py
```

```{literalinclude} ../../examples/deep_search.py
:language: python
```

## Reading the result

Compare each search to the fixed-grid control with the same number of Adam epochs. The three data splits overlap.
