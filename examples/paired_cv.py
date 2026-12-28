"""Compare geometry searches to a matched fixed-grid control on real tabular data."""

from sklearn.datasets import load_diabetes, load_wine
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

from metakan import GeometryKanClassifier, GeometryKanRegressor, KnotKanClassifier, KnotKanRegressor


def compare(X, y, geometry, knots, splitter, scoring):
    splits = list(splitter.split(X, y))
    options = {
        "hidden_layers": (6, 4),
        "grid_size": 4,
        "bound": 0.5,
        "pretrain_epochs": 40,
        "validation_fraction": 0.2,
        "random_state": 7,
    }
    budget = {"epoch": 3, "pop_size": 8}
    # optim=None keeps identity warps. With matching seeds, the three models
    # begin from the same pretrained hidden functions. Only the search differs.
    models = {
        "Fixed": geometry(optim=None, **options),
        "Geometry": geometry(optim_params=budget, **options),
        "Knots": knots(optim_params=budget, **options),
    }
    for label, model in models.items():
        losses = -cross_val_score(model, X, y, cv=splits, scoring=scoring, error_score="raise")
        print(f"{label:10s} {losses.mean():.4f} ± {losses.std():.4f}", losses.round(4))


if __name__ == "__main__":
    print("Diabetes MAE")
    compare(
        *load_diabetes(return_X_y=True, scaled=False),
        GeometryKanRegressor,
        KnotKanRegressor,
        KFold(n_splits=5, shuffle=True, random_state=42),
        "neg_mean_absolute_error",
    )
    print("Wine log loss")
    compare(
        *load_wine(return_X_y=True),
        GeometryKanClassifier,
        KnotKanClassifier,
        StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        "neg_log_loss",
    )
