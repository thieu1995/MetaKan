"""Select per-layer edge families inside CV on a nonlinear classification task."""

from sklearn.datasets import make_moons
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from metakan import DataTransformer, GeometryKanClassifier, KnotKanClassifier


def main():
    X, y = make_moons(n_samples=400, noise=0.18, random_state=8)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=9)
    options = {
        "hidden_layers": (5, 3),
        "grid_size": 4,
        "pretrain_epochs": 25,
        "random_state": 7,
        "optim_params": {"epoch": 2, "pop_size": 5},
    }
    # The final entry in each tuple describes the output layer.
    geometry = GeometryKanClassifier(**options)
    knots = KnotKanClassifier(**options)
    pipe = Pipeline([("scale", DataTransformer("power")), ("kan", geometry)])
    # Two dictionaries keep incompatible basis choices away from KnotKAN.
    # Wavelets follow https://arxiv.org/abs/2405.12832 and the P1 grid uses
    # piecewise linear interpolation https://arxiv.org/abs/2410.03801.
    grid = [
        {
            "kan": [geometry],
            "kan__basis": [
                ("legendre", "relu", "spline"),
                ("bsrbf", "mexican_hat", "rbf"),
                ("morlet", "dog", "chebyshev"),
            ],
        },
        {"kan": [knots], "kan__basis": [("p1", "spline", "p1"), "spline"]},
    ]
    cv = StratifiedKFold(3, shuffle=True, random_state=12)
    search = GridSearchCV(pipe, grid, cv=cv, scoring="neg_log_loss", error_score="raise")
    search.fit(X_train, y_train)
    selected = search.best_estimator_[-1]
    print(type(selected).__name__, selected.basis)
    print("Mean CV log loss", -search.best_score_)
    print("Test log loss", -search.score(X_test, y_test))


if __name__ == "__main__":
    main()
