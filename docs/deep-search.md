# 🔬 Deep GeometryKAN and KnotKAN

## Which parameters remain linear?

For a one-layer regressor each edge takes a single input. Summing these edges
produces an additive function. On the four corners (±1, ±1), every additive
function has zero mixed difference. The product x₁x₂ has mixed difference four.
Moving knots cannot remove that restriction. A hidden layer can form x₁+x₂
and x₁−x₂, after which a second layer can approximate their squares and subtract
them. Dividing the difference by four gives the product.

For a fixed geometry and fixed hidden coefficients, compute the hidden features H
and expand them in the last layer's basis to form D. The last prediction is
`D @ W.T + b`. A neural network with several hidden layers is nonlinear in its
earlier coefficients because later bases act on those coefficients' outputs.
A single least-squares solve for every layer would therefore be invalid.

This separation follows the principle of [variable projection for deep networks](https://arxiv.org/abs/2007.13171).
That paper studies Gauss–Newton optimization of the reduced problem. MetaKan
uses a population search with a separately pretrained hidden network.
[HKAN](https://arxiv.org/abs/2501.18199) explores randomized bases and hierarchical
stacking. Here the zero-epoch option draws hidden coefficients once and solves
only the output layer. The algorithm below is a MetaKan design.

## One fit, step by step

1. Split off optional validation rows, then estimate feature and target scaling
   on training rows. No external test data enters this process.
2. With hidden layers, initialize a complete KAN and train it on training rows
   with full-batch Adam. Keep the hidden coefficients and biases. Discard the
   temporary output parameters. Set `pretrain_epochs=0` to keep random hidden
   coefficients for comparison. Additive models skip this stage.
3. For each MEALPY candidate, split its vector into one block per layer.
   GeometryKAN applies shifts and positive scales to the inputs of each layer.
   KnotKAN constructs one monotone partition per incoming coordinate. The
   partitions are shared across outputs within that layer.
4. Recompute the hidden activations for that candidate. The hidden coefficients
   stay fixed, but moving a grid or shifting inputs changes the hidden features.
   Fit a fresh output using ridge for regression or logistic regression for
   classification. The intercept is unpenalized. The inner fit sees training
   rows only. A binary logistic fit uses logits [0, log-odds].
5. Rank candidates by unpenalized standardized MSE or cross entropy on the
   validation rows if supplied, otherwise on training rows. For deep models also
   evaluate a zero vector, which gives identity warps or uniform grids. It uses
   the same pretrained hidden coefficients and a new output solve. Retain the
   lower loss. The hidden weights receive no further gradient updates.
6. At prediction, reuse the selected basis parameters, hidden coefficients and
   fitted output. Prediction performs no optimization.

Use `optim=None` to fit the zero-vector control directly. Compare its held-out
score with the searched model using the same seeds and splits. For a fitted
search, `best_fitness_` records the optimizer result, `reference_fitness_`
records the deep control and `selected_fitness_` records the final choice.
A decrease in validation loss can coexist with worse test error.

## How large is the search?

Let widths be (d₀, d₁, …, dL), with dL the number of output channels, and
let S = d₀ + … + d(L−1). GeometryKAN uses **2S** variables. KnotKAN uses
**(G−1)S** variables for G intervals. The output count affects the cost of the
inner fit but does not add grid coordinates. A mixed model with Bℓ coefficients
per edge at layer ℓ stores Σ d(ℓ+1) × (dℓ Bℓ + 1) coefficients and biases.

For widths (2, 6, 4, 1) and four cubic intervals the flat model has
6 × 17 + 4 × 49 + 33 = 331 parameters. Geometry search has 24 variables and
knot search has 36. Ridge solves a design with 32 columns. Smaller populations
reduce the number of solves. Reducing the last hidden width or grid size
reduces the cost of each solve. Large shifts can saturate tanh and large knot
ratios can concentrate resolution in very few intervals.

## Does the search help beyond hidden pretraining?

Run `python examples/deep_search.py` after installation. The script generates
600 samples with independent inputs uniform on [−1, 1], target x₁x₂ plus
Gaussian noise of SD 0.02 and data seed 42. Each of three seeds (3, 7, 11)
reserves 150 rows for testing and divides the remainder into 360 training and
90 validation rows. All methods use the same splits, cubic bases and G = 4.
Search uses OriginalGWO for three iterations with eight agents, bound 0.5 and
ridge alpha 0.1. The table shows test R² from a local CPU run on Python 3.8.20,
scikit-learn 1.3.2 and PyTorch 2.4.1.

| Hidden configuration | Output training | Mean R² | SD |
|---|---|---:|---:|
| Additive | Geometry search + ridge | −0.0240 | 0.0193 |
| Additive | Knot search + ridge | −0.0211 | 0.0191 |
| (6, 4), random | Fixed grid + ridge | 0.4686 | 0.1007 |
| (6, 4), random | Geometry search + ridge | 0.7418 | 0.0402 |
| (6, 4), random | Knot search + ridge | 0.5917 | 0.0372 |
| (6, 4), Adam | Adam for all layers, best of 40 epochs | 0.9617 | 0.0152 |
| (6, 4), Adam | Fixed grid + ridge | 0.9744 | 0.0087 |
| (6, 4), Adam | Geometry search + ridge | 0.9720 | 0.0106 |
| (6, 4), Adam | Knot search + ridge | 0.9761 | 0.0086 |

The fixed-grid control uses the same 40th-epoch hidden weights as both searches.
Pretraining explains most of the gain over the additive models. With random
hidden weights both searches improved on the control. After pretraining, the
knot search improved mean R² by 0.0017. Geometry search kept the control twice
and gave a lower mean R² by 0.0024. Three overlapping splits of one synthetic
dataset cannot establish a general advantage. The methods also differ in
compute. For a classification example with model selection across basis families,
see [mixed_layers.py](../examples/mixed_layers.py).

## Paired cross-validation on tabular data

[paired_cv.py](../examples/paired_cv.py) holds both hidden widths and all 40
pretraining epochs fixed. It compares three models on identical five-fold splits
of the raw scikit-learn Diabetes and Wine datasets. The folds use shuffle seed 42
and stratification for Wine. Each fit uses seed 7, reserves 20% within the training
fold for validation and keeps the remaining rows for learning the hidden parameters,
scalers and output. The search settings match the interaction experiment.

| Dataset and loss | Fixed grid | GeometryKAN | KnotKAN |
|---|---:|---:|---:|
| Diabetes MAE | 48.4008 ± 3.7823 | **45.2282 ± 2.3289** | 47.6859 ± 4.4191 |
| Wine log loss | 0.0851 ± 0.0493 | 0.1212 ± 0.0958 | **0.0736 ± 0.0437** |

Values are means and population SD across outer folds in the same Python 3.8
environment. Lower is better. Geometry search reduced MAE on four of the five
Diabetes folds. On Wine it increased mean log loss. The validation fallback
protects only the internal score. These small datasets, a single split seed and a
single search budget limit how far the results generalize. Compare each method
with its control on your own folds before increasing the search budget.
