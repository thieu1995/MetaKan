"""Shared scikit-learn fit and prediction protocol."""

from numbers import Integral, Real

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, is_classifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

from ._network import BASES, Network

try:
    from sklearn.utils.validation import validate_data
except ImportError:  # scikit-learn < 1.6

    def validate_data(estimator, *args, **kwargs):
        return estimator._validate_data(*args, **kwargs)


def positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def positive(name, value):
    if not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


class BaseKan(BaseEstimator):
    def __sklearn_is_fitted__(self):
        return hasattr(self, "params_")

    def fit(self, X, y):
        """Learn all preprocessing and model parameters from this fold only."""
        for name in list(vars(self)):
            if name.endswith("_"):
                delattr(self, name)
        classification = is_classifier(self)
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=not classification)
        if classification:
            check_classification_targets(y)
            labels = LabelEncoder().fit(y)
            self.classes_ = labels.classes_
            if len(self.classes_) < 2:
                raise ValueError("At least two classes are required, got 1 class")
            y = labels.transform(y)
        else:
            y = np.asarray(y, dtype=np.float64)
            if not np.isfinite(y).all():
                raise ValueError("y must be finite")
        positive_int("grid_size", self.grid_size)
        for size in self.hidden_layers:
            positive_int("hidden layer width", size)
        widths = (X.shape[1], *self.hidden_layers, len(self.classes_) if classification else 1)
        names = self.basis if isinstance(self.basis, (list, tuple)) else (self.basis,)
        if any(not isinstance(name, str) or name not in BASES for name in names):
            raise ValueError(f"basis entries must be one of {tuple(BASES)}")
        if isinstance(self.basis, str):
            basis = BASES[self.basis](self.grid_size)
        else:
            if len(names) != len(widths) - 1:
                raise ValueError("Provide one basis per hidden layer plus one for the output")
            basis = tuple(BASES[name](self.grid_size) for name in names)
        self.network_ = Network(widths, basis)
        self.n_parameters_ = self.network_.n_params

        rng = np.random.default_rng(self.random_state)
        self.seed_ = int(rng.integers(2**31))
        fraction = getattr(self, "validation_fraction", 0)
        if not 0 <= fraction < 1:
            raise ValueError("validation_fraction must be in [0, 1)")
        train = np.arange(len(y))
        valid = None
        if fraction:
            train, valid = train_test_split(
                train,
                test_size=fraction,
                random_state=self.seed_,
                stratify=y if classification else None,
            )
            if classification and len(np.unique(y[train])) != len(self.classes_):
                raise ValueError("Training split must contain every class")
        self.n_train_ = len(train)
        self.n_validation_ = len(y) - len(train)
        self.scaler_ = StandardScaler().fit(X[train])
        features = torch.from_numpy(self.scaler_.transform(X))
        if classification:
            targets = torch.tensor(y, dtype=torch.long)
        else:
            self.target_scaler_ = StandardScaler().fit(y[train, None])
            targets = torch.from_numpy(self.target_scaler_.transform(y[:, None]).ravel())
        validation = None if valid is None else (features[valid], targets[valid])
        params = self._train((features[train], targets[train]), validation, rng)
        if not torch.isfinite(params).all():
            raise ValueError("Non-finite model parameters")
        self.params_ = params.detach().clone()
        return self

    def _output(self, X):
        check_is_fitted(self, "params_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return self.network_(torch.from_numpy(self.scaler_.transform(X)), self.params_)

    def evaluate(self, X, y, metrics=None):
        """Return named PerMetrics scores on an explicitly supplied data set."""
        from permetrics import ClassificationMetric, RegressionMetric

        pred = self.predict(X)
        if is_classifier(self):
            encoder = LabelEncoder().fit(self.classes_)
            evaluator = ClassificationMetric(encoder.transform(y), encoder.transform(pred))
            default = ["AS", "F1S"]
            names = default if metrics is None else metrics
            return evaluator.get_metrics_by_list_names(names, [{"average": "macro"}] * len(names))
        else:
            evaluator = RegressionMetric(np.asarray(y), pred)
            default = ["RMSE", "MAE", "R2"]
        return evaluator.get_metrics_by_list_names(default if metrics is None else metrics)


class Regression(RegressorMixin):
    def predict(self, X):
        """Predict in the original target units."""
        output = self._output(X)
        return self.target_scaler_.inverse_transform(output.numpy()).ravel()


class Classification(ClassifierMixin):
    def predict_proba(self, X):
        """Return probabilities in classes_ order."""
        return self._output(X).softmax(dim=1).numpy()

    def predict(self, X):
        """Predict original class labels."""
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]
