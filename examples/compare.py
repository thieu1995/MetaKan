"""Compare training methods using paired folds and two initialization seeds."""

from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold, train_test_split

from metakan import (
    GeometryKanRegressor,
    HybridKanRegressor,
    KanRegressor,
    KnotKanRegressor,
    MhaKanComparator,
    MhaKanRegressor,
    PrunedKanRegressor,
)


def main():
    X, y = load_diabetes(return_X_y=True, scaled=False)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    budget = {"epoch": 3, "pop_size": 8}
    models = {
        "Adam": KanRegressor(hidden_layers=()),
        "Direct": MhaKanRegressor(hidden_layers=(), optim_params=budget),
        "Hybrid": HybridKanRegressor(hidden_layers=(), optim_params=budget),
        "Pruned": PrunedKanRegressor(hidden_layers=(), optim_params=budget),
        "Geometry": GeometryKanRegressor(optim_params=budget),
        "Knots": KnotKanRegressor(optim_params=budget),
    }
    # The comparator fills unset estimator seeds. Each model sees the same
    # splits and the same two trial seeds. A score array has shape (2, 3).
    comparison = MhaKanComparator(
        models,
        cv=KFold(3, shuffle=True, random_state=7),
        n_trials=2,
        scoring="neg_mean_absolute_error",
        random_state=42,
    )
    comparison.fit(X_train, y_train)
    for name, scores in comparison.scores_.items():
        print(f"{name:10s} CV MAE {-scores.mean():.3f} (SD {scores.std():.3f})")
    # Unlike the tuner, the comparator produces a ranking. Refit the winner
    # before using the held-out rows. Negating the CV scores above recovers MAE.
    chosen = models[comparison.best_name_].set_params(random_state=42).fit(X_train, y_train)
    print(comparison.best_name_, "test", chosen.evaluate(X_test, y_test))


if __name__ == "__main__":
    main()
