from __future__ import annotations

from abc import ABC, abstractmethod

from torch import Tensor

from ....elementwise_loss import ElementwiseLoss
from ....loss import Loss
from .method import BinaryClassificationLossMethod


class BinaryClassificationLoss(ElementwiseLoss, ABC):
    """
    Loss of independent yes/no logits against targets of the same shape, for binary and multi-label classification.

    The predictions are logits (before the sigmoid), and the targets are probabilities of the positive class: 0 or 1,
    or values in between for soft labels.
    """

    @staticmethod
    def type_of(method: BinaryClassificationLossMethod) -> type[BinaryClassificationLoss]:
        """
        Get the loss class of a method.

        Parameters
        ----------
        method : BinaryClassificationLossMethod
            The method.

        Returns
        -------
        type[BinaryClassificationLoss]
            The loss class registered under the method.

        Raises
        ------
        LookupError
            If no loss is registered under the method.
        TypeError
            If the loss registered under the method belongs to another family.
        """
        loss_type: type[Loss] = Loss._registered_type(method)
        if not issubclass(loss_type, BinaryClassificationLoss):
            raise TypeError(f"{method} names {loss_type.__name__}, which is not a BinaryClassificationLoss")
        return loss_type

    @abstractmethod
    def _compute_elementwise(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """
        Compute the loss of each logit against the target probability at the same position.
        """
