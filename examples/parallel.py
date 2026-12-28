"""Run from a script. Use process mode on hosts with at least three CPU cores."""

import os

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from metakan import MhaKanClassifier


def main():
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=1)
    # Single may update immediately. Swarm evaluates a generation sequentially.
    # Thread and process parallelize evaluations. Only those two need workers.
    modes = ["single", "swarm", "thread"]
    if (os.cpu_count() or 1) >= 3:
        modes.append("process")
    results = {}
    for mode in modes:
        model = MhaKanClassifier(
            hidden_layers=(),
            basis="rbf",
            optim="OriginalGWO",
            optim_params={"epoch": 2, "pop_size": 10},
            mode=mode,
            n_workers=2 if mode in ("thread", "process") else None,
            random_state=42,
        ).fit(X_train, y_train)
        results[mode] = model.predict_proba(X_test)
        print(mode, model.evaluate(X_test, y_test))
    # This equivalence check is specific to the seeded GWO configuration here.
    for mode in modes[2:]:
        np.testing.assert_allclose(results[mode], results["swarm"])


if __name__ == "__main__":
    main()
