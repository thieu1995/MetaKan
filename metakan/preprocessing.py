"""Composable, reversible scaling for scikit-learn pipelines."""

from typing import ClassVar

from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    MaxAbsScaler,
    MinMaxScaler,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)
from sklearn.utils.validation import check_is_fitted

from ._base import validate_data


class DataTransformer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Fit an ordered sequence of feature-wise scalers inside each CV fold."""

    SCALERS: ClassVar[dict] = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "maxabs": MaxAbsScaler,
        "robust": RobustScaler,
        "power": PowerTransformer,
    }

    def __init__(self, scaling_methods=("standard",), list_dict_paras=None):
        self.scaling_methods = scaling_methods
        self.list_dict_paras = list_dict_paras

    def fit(self, X, y=None):
        methods = self.scaling_methods
        if isinstance(methods, str):
            methods = (methods,)
        configs = self.list_dict_paras
        if configs is None:
            configs = [{} for _ in methods]
        if not methods or len(methods) != len(configs):
            raise ValueError("Provide one parameter dictionary per scaling method")
        steps = []
        for method, params in zip(methods, configs):
            if method not in self.SCALERS:
                raise ValueError(f"Unknown scaling method {method!r}")
            if params.get("copy") is False:
                raise ValueError("copy=False would modify the caller's data")
            steps.append(self.SCALERS[method](**params))
        self.pipeline_ = make_pipeline(*steps).fit(validate_data(self, X))
        return self

    def transform(self, X):
        check_is_fitted(self, "pipeline_")
        return self.pipeline_.transform(validate_data(self, X, reset=False))

    def inverse_transform(self, X):
        check_is_fitted(self, "pipeline_")
        return self.pipeline_.inverse_transform(validate_data(self, X, reset=False))
