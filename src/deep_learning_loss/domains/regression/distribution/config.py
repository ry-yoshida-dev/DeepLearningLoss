from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer
from parameter_validator import ParameterValidator

from ....loss_config import LossConfig
from .loss import DistributionLoss
from .method import DistributionLossMethod


@dataclass(frozen=True, eq=False)
class DistributionLossConfig(LossConfig):
    """
    A distribution loss and its parameters, as written in a config section.

    Builds from a section such as ``{method: gaussian, parameters: {}}`` through DataclassInitializer or
    DictConfigHandler. The parameters are validated on construction, and two configs are equal when they build equal
    losses.

    Attributes
    ----------
    method : DistributionLossMethod
        The loss, written by value.
    parameters : dict[str, object | None]
        Fields of the loss class; missing fields take their defaults.
    """

    method: DistributionLossMethod = DistributionLossMethod.GAUSSIAN
    parameters: dict[str, object | None] = field(default_factory=dict[str, object | None])

    @override
    def build(self) -> DistributionLoss:
        """
        Build the loss.

        Returns
        -------
        DistributionLoss
            The loss of the method, with the parameters.

        Raises
        ------
        TypeError
            If method is not a ``DistributionLossMethod`` or parameters is not a dictionary.
        """
        ParameterValidator.require_instances(DistributionLossMethod, method=self.method)
        ParameterValidator.require_instances(dict, parameters=self.parameters)
        return DataclassInitializer.build(DistributionLoss.type_of(self.method), self.parameters)
