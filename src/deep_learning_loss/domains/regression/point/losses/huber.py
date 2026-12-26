from dataclasses import dataclass
from typing import override

import torch.nn.functional as functional
from parameter_validator import ParameterValidator
from torch import Tensor

from ..loss import PointLoss
from ..method import PointLossMethod


@dataclass(frozen=True)
class HuberLoss(PointLoss, method=PointLossMethod.HUBER):
    """
    MSE for small errors and MAE for large ones; robust to outliers with a tunable threshold.

    Quadratic for errors up to ``delta`` and linear beyond, so outliers weigh less.

    Attributes
    ----------
    delta : float
        Error at which the loss turns from quadratic to linear, in the scale of the targets.

    Raises
    ------
    ValueError
        If delta is not positive.
    """

    delta: float = 1.0

    def __post_init__(self) -> None:
        ParameterValidator.require_finite_numbers(delta=self.delta)
        if self.delta <= 0.0:
            raise ValueError(f"delta must be positive, got {self.delta}")

    @override
    def _compute_elementwise(self, predictions: Tensor, targets: Tensor) -> Tensor:
        return functional.huber_loss(predictions, targets, reduction="none", delta=self.delta)
