from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer
from parameter_validator import ParameterValidator

from ....loss_config import LossConfig
from .method import GradientPenaltyMethod
from .penalty import GradientPenalty


@dataclass(frozen=True, eq=False)
class GradientPenaltyConfig(LossConfig):
    """
    A gradient penalty and its parameters, as written in a config section.

    Builds from a section such as ``{method: r1, parameters: {}}`` through DataclassInitializer or
    DictConfigHandler. The parameters are validated on construction, and two configs are equal when they build equal
    losses.

    Attributes
    ----------
    method : GradientPenaltyMethod
        The loss, written by value.
    parameters : dict[str, object | None]
        Fields of the loss class; missing fields take their defaults.
    """

    method: GradientPenaltyMethod = GradientPenaltyMethod.R1
    parameters: dict[str, object | None] = field(default_factory=dict[str, object | None])

    @override
    def build(self) -> GradientPenalty:
        """
        Build the loss.

        Returns
        -------
        GradientPenalty
            The loss of the method, with the parameters.

        Raises
        ------
        TypeError
            If method is not a ``GradientPenaltyMethod`` or parameters is not a dictionary.
        """
        ParameterValidator.require_instances(GradientPenaltyMethod, method=self.method)
        ParameterValidator.require_instances(dict, parameters=self.parameters)
        return DataclassInitializer.build(GradientPenalty.type_of(self.method), self.parameters)
