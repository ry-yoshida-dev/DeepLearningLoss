from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer
from parameter_validator import ParameterValidator

from ...loss_config import LossConfig
from .loss import RankingLoss
from .method import RankingLossMethod


@dataclass(frozen=True, eq=False)
class RankingLossConfig(LossConfig):
    """
    A ranking loss and its parameters, as written in a config section.

    Builds from a section such as ``{method: list_net, parameters: {}}`` through DataclassInitializer or
    DictConfigHandler. The parameters are validated on construction, and two configs are equal when they build equal
    losses.

    Attributes
    ----------
    method : RankingLossMethod
        The loss, written by value.
    parameters : dict[str, object | None]
        Fields of the loss class; missing fields take their defaults.
    """

    method: RankingLossMethod = RankingLossMethod.LIST_NET
    parameters: dict[str, object | None] = field(default_factory=dict[str, object | None])

    @override
    def build(self) -> RankingLoss:
        """
        Build the loss.

        Returns
        -------
        RankingLoss
            The loss of the method, with the parameters.

        Raises
        ------
        TypeError
            If method is not a ``RankingLossMethod`` or parameters is not a dictionary.
        """
        ParameterValidator.require_instances(RankingLossMethod, method=self.method)
        ParameterValidator.require_instances(dict, parameters=self.parameters)
        return DataclassInitializer.build(RankingLoss.type_of(self.method), self.parameters)
