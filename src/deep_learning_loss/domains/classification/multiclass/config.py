from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer
from parameter_validator import ParameterValidator

from ....loss_config import LossConfig
from .loss import ClassificationLoss
from .method import ClassificationLossMethod


@dataclass(frozen=True, eq=False)
class ClassificationLossConfig(LossConfig):
    """
    A multiclass classification loss and its parameters, as written in a config section.

    Builds from a section such as ``{method: cross_entropy, parameters: {}}`` through DataclassInitializer or
    DictConfigHandler. The parameters are validated on construction, and two configs are equal when they build equal
    losses.

    Attributes
    ----------
    method : ClassificationLossMethod
        The loss, written by value.
    parameters : dict[str, object | None]
        Fields of the loss class; missing fields take their defaults.
    """

    method: ClassificationLossMethod = ClassificationLossMethod.CROSS_ENTROPY
    parameters: dict[str, object | None] = field(default_factory=dict[str, object | None])

    @override
    def build(self) -> ClassificationLoss:
        """
        Build the loss.

        Returns
        -------
        ClassificationLoss
            The loss of the method, with the parameters.

        Raises
        ------
        TypeError
            If method is not a ``ClassificationLossMethod`` or parameters is not a dictionary.
        """
        ParameterValidator.require_instances(ClassificationLossMethod, method=self.method)
        ParameterValidator.require_instances(dict, parameters=self.parameters)
        return DataclassInitializer.build(ClassificationLoss.type_of(self.method), self.parameters)
