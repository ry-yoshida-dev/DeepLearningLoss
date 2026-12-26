from __future__ import annotations

from abc import ABC, abstractmethod

from torch import Tensor

from ....elementwise_loss import ElementwiseLoss
from ....loss import Loss
from .method import PointLossMethod


class PointLoss(ElementwiseLoss, ABC):
    """
    Loss between point predictions and targets of the same shape, defined by the error of each value.

    Use it for regression, forecasting, reconstruction and any task whose network outputs the target values directly.
    """

    @staticmethod
    def type_of(method: PointLossMethod) -> type[PointLoss]:
        """
        Get the loss class of a method.

        Parameters
        ----------
        method : PointLossMethod
            The method.

        Returns
        -------
        type[PointLoss]
            The loss class registered under the method.

        Raises
        ------
        LookupError
            If no loss is registered under the method.
        TypeError
            If the loss registered under the method belongs to another family.
        """
        loss_type: type[Loss] = Loss._registered_type(method)
        if not issubclass(loss_type, PointLoss):
            raise TypeError(f"{method} names {loss_type.__name__}, which is not a PointLoss")
        return loss_type

    @abstractmethod
    def _compute_elementwise(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """
        Compute the non-negative loss of each predicted value against the target value at the same position.
        """
