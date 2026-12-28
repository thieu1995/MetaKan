"""MetaKan: Kolmogorov–Arnold networks for scikit-learn."""

from .gradient import KanClassifier, KanRegressor

__version__ = "0.0.1"
__all__ = ["KanClassifier", "KanRegressor"]

from .search import MhaKanClassifier, MhaKanRegressor

__all__ += ["MhaKanClassifier", "MhaKanRegressor"]
