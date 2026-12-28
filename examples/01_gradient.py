"""Start here. Learn edge functions with Adam and inspect a validation checkpoint.

Liu et al. introduce learnable univariate functions on edges in
https://arxiv.org/abs/2404.19756. This example uses a fixed cubic grid.
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from metakan import KanClassifier, KanRegressor


def regression():
    # sklearn expects a matrix of features, even with one input, and a 1D target.
    X = np.linspace(-2, 2, 240).reshape(-1, 1)
    y = np.sin(3 * X[:, 0]) + 0.2 * X[:, 0]
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=7)

    # A single edge is enough here. grid_size counts spline intervals.
    # fit standardizes X and y on the training rows, then Adam minimizes MSE.
    model = KanRegressor(hidden_layers=(), grid_size=10, epochs=200, random_state=7)
    model.fit(X_train, y_train)
    # predict reverses target scaling. The returned values use the units of y.
    print("Predictions at x=0 and x=1", model.predict([[0.0], [1.0]]))
    print("Test metrics", model.evaluate(X_test, y_test, metrics=["RMSE", "MAE"]))


def classification():
    iris = load_iris()
    # Original labels can be strings. Stratification preserves the class proportions.
    X, y = iris.data, iris.target_names[iris.target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=7)
    # Four inputs feed six hidden units, then one logit per species. Each edge
    # learns its own coefficients. Adam minimizes multiclass cross entropy.
    model = KanClassifier(
        hidden_layers=(6,), epochs=100, validation_fraction=0.2, patience=10, random_state=7
    )
    model.fit(X_train, y_train)
    # Only the training partition supplies the validation rows. fit restores
    # the checkpoint with the lowest validation loss, which can be epoch zero.
    print("Selected epoch", model.best_epoch_, "of", model.n_iter_)
    print("Predicted species", model.predict(X_test[:1])[0])
    print("Probabilities", dict(zip(model.classes_, model.predict_proba(X_test[:1])[0])))
    print("Test accuracy", model.score(X_test, y_test))


if __name__ == "__main__":
    regression()
    classification()
