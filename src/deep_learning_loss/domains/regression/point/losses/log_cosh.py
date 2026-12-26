import math
from dataclasses import dataclass
from typing import override

import torch.nn.functional as functional
from torch import Tensor

from ..loss import PointLoss
from ..method import PointLossMethod


@dataclass(frozen=True)
class LogCoshLoss(PointLoss, method=PointLossMethod.LOG_COSH):
    """
    Smooth loss between MSE and MAE; robust to outliers without a threshold to tune.

    Logarithm of the hyperbolic cosine of the error: about half the squared error near zero and the absolute error
    beyond, like Huber but smooth everywhere and without a threshold to tune.
    """

    @override
    def _compute_elementwise(self, predictions: Tensor, targets: Tensor) -> Tensor:
        # log(cosh(x)) = |x| + log(1 + exp(-2|x|)) - log(2), which does not overflow for large errors.
        errors: Tensor = (predictions - targets).abs()
        return errors + functional.softplus(-2.0 * errors) - math.log(2.0)
