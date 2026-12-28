# Fit all coefficients with MEALPY

**MhaKanRegressor · MhaKanClassifier**

Train with grey wolves for regression and particles for classification.

{download}`Download 02_population.py <../../examples/02_population.py>`

```bash
python examples/02_population.py
```

```{literalinclude} ../../examples/02_population.py
:language: python
```

## Reading the result

Start small. One more hidden unit adds several coefficients per incident edge. Check `search_dim_` before increasing `pop_size`.
