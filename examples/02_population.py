"""Optimize every edge coefficient and bias with MEALPY.

MEALPY reference https://doi.org/10.1016/j.sysarc.2023.102871
Gaussian bases follow the FastKAN idea https://arxiv.org/abs/2405.06721
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from metakan import MhaKanClassifier, MhaKanRegressor


def main():
    X = np.linspace(-1, 1, 200)[:, None]
    y = np.cos(3 * X[:, 0])
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=12)
    # Each grey wolf proposes a full network. For one RBF edge with four
    # intervals that means five Gaussian coefficients, one SiLU weight and a bias.
    model = MhaKanRegressor(
        hidden_layers=(),
        basis="rbf",
        grid_size=4,
        bound=2.0,
        optim="OriginalGWO",
        optim_params={"epoch": 30, "pop_size": 16},
        random_state=12,
    )
    model.fit(X_train, y_train)
    print("Variables in each candidate", model.search_dim_)
    # Smaller is better. The curve reports standardized training MSE. Report
    # RMSE on the test partition separately to see errors in original units.
    print("First and last best loss", model.search_curve_[0], model.search_curve_[-1])
    print("Test", model.evaluate(X_test, y_test, metrics=["RMSE"]))

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=12)
    # PSO now minimizes cross entropy. OriginalPSO updates particles sequentially.
    # Fewer basis terms keep the population vectors small.
    clf = MhaKanClassifier(
        hidden_layers=(),
        basis="legendre",
        grid_size=2,
        optim="OriginalPSO",
        optim_params={"epoch": 20, "pop_size": 15},
        mode="single",
        random_state=12,
    )
    clf.fit(X_train, y_train)
    print("Predictions", clf.predict(X_test[:5]))
    print("Test accuracy and macro F1", clf.evaluate(X_test, y_test))


if __name__ == "__main__":
    main()
