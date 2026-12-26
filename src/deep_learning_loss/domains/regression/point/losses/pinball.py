from dataclasses import dataclass
from typing import override

import torch
from parameter_validator import ParameterValidator
from torch import Tensor

from ..loss import PointLoss
from ..method import PointLossMethod


@dataclass(frozen=True)
class PinballLoss(PointLoss, method=PointLossMethod.PINBALL):
    """
    Quantile loss; trains a prediction of one quantile, such as a bound of a prediction interval.

    Pinball (quantile) loss, whose minimizer is the conditional quantile of ``level``; train one output per level for
    prediction intervals.

    Under-predictions weigh ``level`` and over-predictions ``1 - level``; level 0.5 gives half the absolute error.

    Attributes
    ----------
    level : float
        The quantile level, in (0, 1).

    Raises
    ------
    ValueError
        If level is not in (0, 1).
    """

    level: float = 0.5

    def __post_init__(self) -> None:
        ParameterValidator.require_open_unit_interval(level=self.level)

    @override
    def _compute_elementwise(self, predictions: Tensor, targets: Tensor) -> Tensor:
        errors: Tensor = targets - predictions
        return torch.maximum(self.level * errors, (self.level - 1.0) * errors)
