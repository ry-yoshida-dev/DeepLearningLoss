from dataclasses import dataclass
from typing import override

from torch import Tensor

from ..loss import PointLoss
from ..method import PointLossMethod


@dataclass(frozen=True)
class MSELoss(PointLoss, method=PointLossMethod.MSE):
    """
    Default regression loss; predicts the conditional mean, and large errors dominate.
    """

    @override
    def _compute_elementwise(self, predictions: Tensor, targets: Tensor) -> Tensor:
        return (predictions - targets).pow(2)
