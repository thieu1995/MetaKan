"""Population-based initialization followed by gradient refinement."""

from ._base import Classification, Regression
from .gradient import adam
from .search import _Search


class _Hybrid(_Search):
    def __init__(
        self,
        hidden_layers=(4,),
        basis="spline",
        grid_size=5,
        optim="OriginalGWO",
        optim_params=None,
        bound=1.0,
        mode="single",
        n_workers=None,
        termination=None,
        random_state=None,
        epochs=100,
        learning_rate=0.03,
        batch_size=None,
        validation_fraction=0.0,
        patience=None,
    ):
        super().__init__(
            hidden_layers,
            basis,
            grid_size,
            optim,
            optim_params,
            bound,
            mode,
            n_workers,
            termination,
            random_state,
        )
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.validation_fraction = validation_fraction
        self.patience = patience

    def _train(self, train, validation, rng):
        initial = super()._train(train, validation, rng)
        return adam(self, initial, train, validation, rng)


class HybridKanRegressor(Regression, _Hybrid):
    """Refine the best MEALPY solution with Adam on the same training rows."""


class HybridKanClassifier(Classification, _Hybrid):
    """Initialize with MEALPY and fine-tune softmax logits with Adam."""
