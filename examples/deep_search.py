"""Compare depth and hidden pretraining on a pure two-input interaction."""

import numpy as np
from sklearn.model_selection import train_test_split

from metakan import GeometryKanRegressor, KanRegressor, KnotKanRegressor


def main():
    rng = np.random.default_rng(42)
    X = rng.uniform(-1, 1, (600, 2))
    y = X[:, 0] * X[:, 1] + rng.normal(0, 0.02, len(X))
    # An additive model cannot represent x1*x2. Hidden units mix coordinates
    # before the output expansion. See https://arxiv.org/abs/2007.13171 for
    # the idea of fitting the output separately from nonlinear features.
    deep = (6, 4)
    budget = {"epoch": 3, "pop_size": 8}
    # These are prespecified comparisons. Test rows never select a geometry.
    rows = {}
    for seed in (3, 7, 11):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=seed)
        common = {"random_state": seed, "grid_size": 4, "validation_fraction": 0.2}
        adam = KanRegressor(hidden_layers=deep, epochs=40, **common).fit(X_train, y_train)
        rows.setdefault("Adam", []).append(adam.score(X_test, y_test))
        # With the same cubic grid and seed both models share this control.
        for epochs in (0, 40):
            control = GeometryKanRegressor(
                hidden_layers=deep, pretrain_epochs=epochs, optim=None, **common
            ).fit(X_train, y_train)
            rows.setdefault(f"Fixed grid + ridge, Adam epochs={epochs}", []).append(
                control.score(X_test, y_test)
            )
        for cls in (GeometryKanRegressor, KnotKanRegressor):
            for layers, epochs in [((), 0), (deep, 0), (deep, 40)]:
                model = cls(
                    hidden_layers=layers,
                    pretrain_epochs=epochs,
                    bound=0.5,
                    optim_params=budget,
                    **common,
                ).fit(X_train, y_train)
                name = f"{cls.__name__} {layers} Adam epochs={epochs}"
                rows.setdefault(name, []).append(model.score(X_test, y_test))
                if layers:
                    print(
                        f"{seed} {name} validation loss {model.reference_fitness_:.5f}"
                        f" -> {model.selected_fitness_:.5f}, dimension {model.search_dim_}"
                    )
    print("Held-out R² across three splits")
    for name, scores in rows.items():
        print(f"{name:50} {np.mean(scores):.4f} ± {np.std(scores):.4f}")


if __name__ == "__main__":
    main()
