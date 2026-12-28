"""Inspect learned knot positions for cubic and piecewise linear edge functions.

Cubic splines https://arxiv.org/abs/2404.19756
Piecewise linear basis https://arxiv.org/abs/2410.03801
"""

import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

from metakan import KnotKanClassifier, KnotKanRegressor


def main():
    X = np.linspace(-1, 1, 300)[:, None]
    y = np.tanh(12 * (X[:, 0] - 0.3))
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=1)
    # The signal changes rapidly around 0.3. Give MEALPY four free log ratios
    # for five intervals. Positive lengths keep the six nodes in order.
    reg = KnotKanRegressor(
        grid_size=5,
        basis="spline",
        alpha=0.01,
        optim_params={"epoch": 10, "pop_size": 10},
        random_state=1,
    )
    reg.fit(X_train, y_train)
    # Nodes live in tanh(standardized X). Only interior nodes have finite inverses.
    interior = np.arctanh(reg.grid_[0, 1:-1])
    print("Interior knots in input units", interior * reg.scaler_.scale_[0] + reg.scaler_.mean_[0])
    print("Test RMSE", reg.evaluate(X_test, y_test, metrics=["RMSE"]))

    X, y = make_moons(n_samples=300, noise=0.15, random_state=1)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=1)
    # Two input features use P1 grids. The five hidden values each get a cubic
    # grid. A logistic fit on the expanded hidden values produces class logits.
    clf = KnotKanClassifier(
        hidden_layers=(5,),
        basis=("p1", "spline"),
        grid_size=4,
        validation_fraction=0.2,
        pretrain_epochs=30,
        optim_params={"epoch": 3, "pop_size": 8},
        random_state=1,
    )
    clf.fit(X_train, y_train)
    print("Grid shapes", [grid.shape for grid in clf.grids_])  # [(2, 5), (5, 5)]
    print("Predictions", clf.predict(X_test[:5]))
    print("Test accuracy", clf.score(X_test, y_test))


if __name__ == "__main__":
    main()
