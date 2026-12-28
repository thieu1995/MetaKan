"""Compare four edge families on training folds, then evaluate once."""

import numpy as np
from sklearn.model_selection import GridSearchCV, KFold, train_test_split

from metakan import HybridKanRegressor


def main():
    rng = np.random.default_rng(42)
    X = rng.uniform(-2, 2, size=(500, 2))
    y = np.sin(2 * X[:, 0]) + 0.3 * X[:, 1] ** 2 + rng.normal(0, 0.05, len(X))
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    # This signal is additive. Empty hidden_layers gives one edge per feature.
    # GWO initializes the coefficients, then Adam refines them in each fold.
    model = HybridKanRegressor(
        hidden_layers=(),
        optim="OriginalGWO",
        optim_params={"epoch": 5, "pop_size": 10},
        epochs=100,
        random_state=42,
    )
    # Compare every basis on identical folds. The negative scorer lets sklearn
    # maximize a score while we minimize RMSE. The best model is refit for us.
    search = GridSearchCV(
        model,
        {"basis": ["spline", "rbf", "chebyshev", "fourier"]},
        scoring="neg_root_mean_squared_error",
        cv=KFold(3, shuffle=True, random_state=42),
        error_score="raise",
    )
    search.fit(X_train, y_train)
    print("Selected", search.best_params_, "CV RMSE", -search.best_score_)
    print("Held-out metrics", search.best_estimator_.evaluate(X_test, y_test))


if __name__ == "__main__":
    main()
