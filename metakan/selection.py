"""Cross-validated, discrete MEALPY search with scikit-learn scoring."""

from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, MetaEstimatorMixin, clone, is_classifier
from sklearn.metrics import check_scoring
from sklearn.model_selection import check_cv, cross_val_score
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from .search import minimize


def _seeded(estimator, seed):
    model = clone(estimator)
    missing = {
        name: seed
        for name, value in model.get_params().items()
        if name.split("__")[-1] == "random_state" and value is None
    }
    return model.set_params(**missing)


@dataclass(frozen=True)
class CVLoss:
    estimator: object
    choices: dict
    X: object
    y: object
    splits: list
    scoring: object
    seed: int

    def decode(self, position):
        return {
            key: values[min(int(u * len(values)), len(values) - 1)]
            for (key, values), u in zip(self.choices.items(), position)
        }

    def model(self, position):
        configured = clone(self.estimator).set_params(**self.decode(position))
        return _seeded(configured, self.seed)

    def scores(self, position):
        values = cross_val_score(
            self.model(position),
            self.X,
            self.y,
            cv=self.splits,
            scoring=self.scoring,
            error_score="raise",
            n_jobs=1,
        )
        if not np.isfinite(values).all():
            raise ValueError("Non-finite CV score. Check the scorer and fold sizes.")
        return values

    def __call__(self, position):
        return -float(self.scores(position).mean())


class MhaKanTuner(MetaEstimatorMixin, BaseEstimator):
    """Choose from discrete parameter lists via mean CV score, then refit."""

    def __init__(
        self,
        estimator,
        param_grid,
        cv=3,
        scoring=None,
        optim="OriginalGWO",
        optim_params=None,
        mode="single",
        n_workers=None,
        termination=None,
        random_state=None,
    ):
        self.estimator = estimator
        self.param_grid = param_grid
        self.cv = cv
        self.scoring = scoring
        self.optim = optim
        self.optim_params = optim_params
        self.mode = mode
        self.n_workers = n_workers
        self.termination = termination
        self.random_state = random_state

    @property
    def _estimator_type(self):  # scikit-learn < 1.6
        return self.estimator._estimator_type

    def __sklearn_tags__(self):
        from sklearn.utils import get_tags

        return get_tags(self.estimator)

    def __sklearn_is_fitted__(self):
        return hasattr(self, "best_estimator_")

    def fit(self, X, y, groups=None):
        """Freeze CV splits once. Fit a fresh clone per candidate and fold."""
        for name in list(vars(self)):
            if name.endswith("_"):
                delattr(self, name)
        if not self.param_grid or not isinstance(self.param_grid, dict):
            raise ValueError("param_grid must be a nonempty dict")
        for key, values in self.param_grid.items():
            if not isinstance(values, (tuple, list, np.ndarray)) or len(values) == 0:
                raise ValueError(f"{key} must have a nonempty sequence of choices")
        self.seed_ = int(np.random.default_rng(self.random_state).integers(2**31))
        cv = check_cv(self.cv, y, classifier=is_classifier(self.estimator))
        splits = list(cv.split(X, y, groups))
        objective = CVLoss(self.estimator, self.param_grid, X, y, splits, self.scoring, self.seed_)
        d = len(self.param_grid)
        best = minimize(self, objective, np.zeros(d), np.ones(d))
        self.best_params_ = objective.decode(best)
        self.best_score_ = -self.best_fitness_
        self.n_splits_ = len(splits)
        self.best_estimator_ = objective.model(best).fit(X, y)
        self.scorer_ = check_scoring(self.best_estimator_, scoring=self.scoring)
        for name in ("classes_", "n_features_in_", "feature_names_in_"):
            if hasattr(self.best_estimator_, name):
                setattr(self, name, getattr(self.best_estimator_, name))
        return self

    def predict(self, X):
        check_is_fitted(self, "best_estimator_")
        return self.best_estimator_.predict(X)

    @available_if(lambda self: hasattr(self.estimator, "predict_proba"))
    def predict_proba(self, X):
        check_is_fitted(self, "best_estimator_")
        return self.best_estimator_.predict_proba(X)

    def score(self, X, y):
        check_is_fitted(self, "best_estimator_")
        return self.scorer_(self.best_estimator_, X, y)


class MhaKanComparator(BaseEstimator):
    """Evaluate named estimators on identical CV folds across seeded trials."""

    def __init__(self, estimators, cv=3, scoring=None, n_trials=1, random_state=None):
        self.estimators = estimators
        self.cv = cv
        self.scoring = scoring
        self.n_trials = n_trials
        self.random_state = random_state

    def fit(self, X, y, groups=None):
        from ._base import positive_int

        positive_int("n_trials", self.n_trials)
        if not self.estimators:
            raise ValueError("Provide a mapping of names to estimators")
        tasks = {is_classifier(est) for est in self.estimators.values()}
        if len(tasks) != 1:
            raise ValueError("Compare only estimators for the same task")
        cv = check_cv(self.cv, y, classifier=tasks.pop())
        splits = list(cv.split(X, y, groups))
        rng = np.random.default_rng(self.random_state)
        self.seeds_ = [int(s) for s in rng.integers(2**31, size=self.n_trials)]
        self.scores_ = {}
        for name, estimator in self.estimators.items():
            self.scores_[name] = np.array(
                [
                    cross_val_score(
                        _seeded(estimator, seed),
                        X,
                        y,
                        cv=splits,
                        scoring=self.scoring,
                        n_jobs=1,
                        error_score="raise",
                    )
                    for seed in self.seeds_
                ]
            )
            if not np.isfinite(self.scores_[name]).all():
                raise ValueError(f"Non-finite CV score for {name}")
        self.mean_scores_ = {k: float(v.mean()) for k, v in self.scores_.items()}
        self.best_name_ = max(self.mean_scores_, key=self.mean_scores_.get)
        return self
