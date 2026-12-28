"""Optimize a whole Pipeline using fixed stratified folds."""

from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from metakan import DataTransformer, KanClassifier, MhaKanTuner


def main():
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=7)
    # Each cloned pipeline learns its power transform inside the current fold.
    # The "kan" step name is the prefix used by the search parameters below.
    pipeline = Pipeline(
        [("scale", DataTransformer("power")), ("kan", KanClassifier(epochs=40, random_state=42))]
    )
    grid = {
        "kan__basis": ["spline", "rbf", "chebyshev"],
        "kan__hidden_layers": [(), (5,), (8,)],
        "kan__grid_size": [3, 5, 7],
    }
    # PSO chooses one value per list. For each proposal the tuner fits a fresh
    # pipeline on the same three folds and maximizes mean macro F1.
    # MEALPY background https://doi.org/10.1016/j.sysarc.2023.102871
    search = MhaKanTuner(
        pipeline,
        grid,
        scoring="f1_macro",
        random_state=7,
        cv=StratifiedKFold(3, shuffle=True, random_state=7),
        optim="OriginalPSO",
        optim_params={"epoch": 2, "pop_size": 5},
    )
    search.fit(X_train, y_train)
    # fit has already refit the winning configuration on all training rows.
    # score uses the configured macro F1. predict returns the original labels.
    print("Selected", search.best_params_, "CV macro-F1", search.best_score_)
    print("First predictions", search.predict(X_test[:5]))
    print("Test macro-F1", search.score(X_test, y_test))


if __name__ == "__main__":
    main()
