"""Use population search to initialize Adam.

Background on the two algorithms
https://doi.org/10.1016/j.sysarc.2023.102871 and https://arxiv.org/abs/1412.6980
"""

from sklearn.datasets import load_diabetes, make_moons
from sklearn.model_selection import train_test_split

from metakan import HybridKanClassifier, HybridKanRegressor


def main():
    X, y = load_diabetes(return_X_y=True, scaled=False)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=2)
    # These are two different budgets. GWO runs 5 iterations with 10 wolves.
    # Adam then runs up to 60 epochs from the best candidate. The bound only
    # constrains GWO. Adam can move outside the initial interval.
    reg = HybridKanRegressor(
        hidden_layers=(4,),
        basis="chebyshev",
        grid_size=3,
        optim="OriginalGWO",
        optim_params={"epoch": 5, "pop_size": 10},
        epochs=60,
        learning_rate=0.02,
        random_state=2,
    )
    reg.fit(X_train, y_train)
    print("Training MSE before and after Adam", reg.best_fitness_, reg.loss_curve_[-1])
    print("Held-out MAE", reg.evaluate(X_test, y_test, metrics=["MAE"]))

    X, y = make_moons(n_samples=300, noise=0.2, random_state=2)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=2)
    # Adam and GWO use the same training rows. Only the Adam checkpoint
    # selection sees the internal validation labels.
    clf = HybridKanClassifier(
        hidden_layers=(5,),
        basis="rbf",
        grid_size=4,
        optim_params={"epoch": 5, "pop_size": 10},
        epochs=80,
        validation_fraction=0.2,
        patience=8,
        random_state=2,
    )
    clf.fit(X_train, y_train)
    print("GWO iterations", len(clf.search_curve_), "selected Adam epoch", clf.best_epoch_)
    print("Class 1 probabilities", clf.predict_proba(X_test[:3])[:, 1])
    print("Held-out accuracy", clf.score(X_test, y_test))


if __name__ == "__main__":
    main()
