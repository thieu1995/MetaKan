"""MetaKan: Kolmogorov–Arnold networks for scikit-learn."""

from .gradient import KanClassifier, KanRegressor

__version__ = "0.0.1"
__all__ = ["KanClassifier", "KanRegressor"]

from .search import MhaKanClassifier, MhaKanRegressor

__all__ += ["MhaKanClassifier", "MhaKanRegressor"]

from .hybrid import HybridKanClassifier, HybridKanRegressor

__all__ += ["HybridKanClassifier", "HybridKanRegressor"]

from .pruning import PrunedKanClassifier, PrunedKanRegressor

__all__ += ["PrunedKanClassifier", "PrunedKanRegressor"]

from .geometry import GeometryKanClassifier, GeometryKanRegressor

__all__ += ["GeometryKanClassifier", "GeometryKanRegressor"]

from .selection import MhaKanTuner

__all__ += ["MhaKanTuner"]
