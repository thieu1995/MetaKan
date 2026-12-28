# Refine a population solution

**HybridKanRegressor · HybridKanClassifier**

Control the MEALPY and Adam budgets separately and compare training losses.

{download}`Download 03_hybrid.py <../../examples/03_hybrid.py>`

```bash
python examples/03_hybrid.py
```

```{literalinclude} ../../examples/03_hybrid.py
:language: python
```

## Reading the result

`optim_params["epoch"]` limits population iterations. `epochs` limits Adam updates through the dataset. Report performance on held-out examples.
