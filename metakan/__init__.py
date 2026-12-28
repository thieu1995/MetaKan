"""MetaKan: Kolmogorov–Arnold networks for scikit-learn."""

from .geometry import GeometryKanClassifier, GeometryKanRegressor
from .gradient import KanClassifier, KanRegressor
from .hybrid import HybridKanClassifier, HybridKanRegressor
from .knots import KnotKanClassifier, KnotKanRegressor
from .preprocessing import DataTransformer
from .pruning import PrunedKanClassifier, PrunedKanRegressor
from .search import MhaKanClassifier, MhaKanRegressor
from .selection import MhaKanComparator, MhaKanTuner

__version__ = "0.0.1"
__all__ = [
    "DataTransformer", "KanClassifier", "KanRegressor", "MhaKanClassifier", "MhaKanRegressor",
    "HybridKanClassifier", "HybridKanRegressor", "PrunedKanClassifier", "PrunedKanRegressor",
    "KnotKanClassifier", "KnotKanRegressor",
    "GeometryKanClassifier", "GeometryKanRegressor", "MhaKanComparator", "MhaKanTuner",
]
