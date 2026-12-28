"""Search layer-wise shifts and scales while solving for output coefficients.

The separation of hidden features and the output solve is inspired by
https://arxiv.org/abs/2007.13171. MetaKAN uses MEALPY for the outer search.
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from metakan import GeometryKanClassifier, GeometryKanRegressor


def main():
    X = np.random.default_rng(42).uniform(-1, 1, (400, 2))
    y = X[:, 0] * X[:, 1]
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=7)
    # Adam first learns the hidden coefficients. Every candidate then changes
    # (input - shift) * exp(log_scale) in each layer. The hidden coefficients
    # stay fixed and ridge fits a new output on the resulting features.
    reg = GeometryKanRegressor(
        hidden_layers=(6, 4),
        grid_size=4,
        pretrain_epochs=40,
        bound=0.5,
        alpha=0.1,
        validation_fraction=0.2,
        optim_params={"epoch": 3, "pop_size": 8},
        random_state=7,
    )
    reg.fit(X_train, y_train)
    print("Search dimension", reg.search_dim_)  # 2 * (2 + 6 + 4)
    for layer, (shift, scale) in enumerate(zip(reg.shifts_, reg.scales_)):
        print("Layer", layer, "shifts", shift.round(2), "scales", scale.round(2))
    # Equal values mean the original geometry tied or beat the sampled warps.
    print("Reference and selected validation loss", reg.reference_fitness_, reg.selected_fitness_)
    print("Test R²", reg.score(X_test, y_test))

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=7)
    # With no hidden units, pretraining is skipped. Logistic regression fits
    # the output for each candidate. alpha controls the regularization strength.
    clf = GeometryKanClassifier(
        hidden_layers=(),
        basis="rbf",
        alpha=0.1,
        optim_params={"epoch": 2, "pop_size": 6},
        random_state=7,
    )
    clf.fit(X_train, y_train)
    print("Input shifts", clf.shift_)
    print("Test metrics", clf.evaluate(X_test, y_test))


if __name__ == "__main__":
    main()
