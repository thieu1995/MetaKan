"""Select entire edge functions after Adam training.

See https://arxiv.org/abs/2404.19756 for KAN sparsification. MetaKAN uses
a population of binary edge masks and a density penalty for this step.
"""

import numpy as np
from sklearn.model_selection import train_test_split

from metakan import PrunedKanClassifier, PrunedKanRegressor


def main():
    X = np.random.default_rng(42).normal(size=(360, 5))
    # Only columns 0 and 2 contribute to the signal. The other columns are noise.
    y = np.sin(X[:, 0]) + 0.5 * X[:, 2]
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    # With no hidden layer there is one edge per feature. Keeping an edge costs
    # penalty / number_of_edges in addition to the standardized training MSE.
    reg = PrunedKanRegressor(
        hidden_layers=(),
        penalty=0.15,
        epochs=80,
        optim_params={"epoch": 8, "pop_size": 12},
        random_state=42,
    )
    reg.fit(X_train, y_train)
    print("Retained feature indices", np.flatnonzero(reg.edge_mask_))
    print("Test R²", reg.score(X_test, y_test))

    # Turn the same signal into a binary label. With hidden units a mask now
    # selects connections across both layers. Its indices no longer name features.
    clf = PrunedKanClassifier(
        hidden_layers=(4,),
        epochs=50,
        penalty=0.1,
        optim_params={"epoch": 5, "pop_size": 10},
        random_state=42,
    )
    clf.fit(X_train, y_train > 0)
    # If no candidate beats the penalized dense model, all edges stay active.
    print("Active edges", clf.n_active_edges_, "of", clf.search_dim_)
    print("Dense and selected objectives", clf.dense_fitness_, clf.selected_fitness_)
    print("Test accuracy", clf.score(X_test, y_test > 0))


if __name__ == "__main__":
    main()
