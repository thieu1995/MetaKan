"""Learn reversible feature transforms without leaking the held-out rows.

See https://scikit-learn.org/stable/common_pitfalls.html for split hygiene.
"""

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline

from metakan import DataTransformer, KanRegressor


def main():
    X, y = load_diabetes(return_X_y=True, scaled=False)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=4)
    # Each dictionary configures the step in the same position. Fit only on
    # training rows, then transform the test rows with the same learned settings.
    transform = DataTransformer(("robust", "minmax"), [{}, {"feature_range": (-1, 1)}])
    transform.fit(X_train)
    scaled = transform.transform(X_test)
    restored = transform.inverse_transform(scaled)
    print("Largest reconstruction error", np.max(np.abs(X_test - restored)))

    # A power transform changes feature shape before the KAN standardizes it.
    # Each CV clone learns the transform from its own training fold.
    pipe = make_pipeline(DataTransformer("power"), KanRegressor(epochs=40, random_state=4))
    scores = cross_val_score(pipe, X_train, y_train, cv=3, scoring="neg_mean_absolute_error")
    print("Mean CV MAE", -scores.mean())
    pipe.fit(X_train, y_train)
    print("Test R²", pipe.score(X_test, y_test))


if __name__ == "__main__":
    main()
