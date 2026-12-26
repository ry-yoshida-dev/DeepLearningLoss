from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer
from parameter_validator import ParameterValidator

from ....loss_config import LossConfig
from .loss import BinaryClassificationLoss
from .method import BinaryClassificationLossMethod


@dataclass(frozen=True, eq=False)
class BinaryClassificationLossConfig(LossConfig):
    """
    A binary classification loss and its parameters, as written in a config section.

    Builds from a section such as ``{method: cross_entropy, parameters: {}}`` through DataclassInitializer or
    DictConfigHandler. The parameters are validated on construction, and two configs are equal when they build equal
    losses.

    Attributes
    ----------
    method : BinaryClassificationLossMethod
        The loss, written by value.
    parameters : dict[str, object | None]
        Fields of the loss class; missing fields take their defaults.
    """

    method: BinaryClassificationLossMethod = BinaryClassificationLossMethod.CROSS_ENTROPY
    parameters: dict[str, object | None] = field(default_factory=dict[str, object | None])

    @override
    def build(self) -> BinaryClassificationLoss:
        """
        Build the loss.

        Returns
        -------
        BinaryClassificationLoss
            The loss of the method, with the parameters.

        Raises
        ------
        TypeError
            If method is not a ``BinaryClassificationLossMethod`` or parameters is not a dictionary.
        """
        ParameterValidator.require_instances(BinaryClassificationLossMethod, method=self.method)
        ParameterValidator.require_instances(dict, parameters=self.parameters)
        return DataclassInitializer.build(BinaryClassificationLoss.type_of(self.method), self.parameters)
