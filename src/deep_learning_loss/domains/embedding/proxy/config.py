from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer
from parameter_validator import ParameterValidator

from ....loss_config import LossConfig
from .loss import ProxyEmbeddingLoss
from .method import ProxyEmbeddingLossMethod


@dataclass(frozen=True, eq=False)
class ProxyEmbeddingLossConfig(LossConfig):
    """
    A proxy embedding loss and its parameters, as written in a config section.

    Builds from a section such as ``{method: arc_face, parameters: {}}`` through DataclassInitializer or
    DictConfigHandler. The parameters are validated on construction, and two configs are equal when they build equal
    losses.

    Attributes
    ----------
    method : ProxyEmbeddingLossMethod
        The loss, written by value.
    parameters : dict[str, object | None]
        Fields of the loss class; missing fields take their defaults.
    """

    method: ProxyEmbeddingLossMethod = ProxyEmbeddingLossMethod.ARC_FACE
    parameters: dict[str, object | None] = field(default_factory=dict[str, object | None])

    @override
    def build(self) -> ProxyEmbeddingLoss:
        """
        Build the loss.

        Returns
        -------
        ProxyEmbeddingLoss
            The loss of the method, with the parameters.

        Raises
        ------
        TypeError
            If method is not a ``ProxyEmbeddingLossMethod`` or parameters is not a dictionary.
        """
        ParameterValidator.require_instances(ProxyEmbeddingLossMethod, method=self.method)
        ParameterValidator.require_instances(dict, parameters=self.parameters)
        return DataclassInitializer.build(ProxyEmbeddingLoss.type_of(self.method), self.parameters)
