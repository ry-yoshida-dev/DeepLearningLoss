from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer
from parameter_validator import ParameterValidator

from ....loss_config import LossConfig
from .loss import PairedEmbeddingLoss
from .method import PairedEmbeddingLossMethod


@dataclass(frozen=True, eq=False)
class PairedEmbeddingLossConfig(LossConfig):
    """
    A paired embedding loss and its parameters, as written in a config section.

    Builds from a section such as ``{method: info_nce, parameters: {}}`` through DataclassInitializer or
    DictConfigHandler. The parameters are validated on construction, and two configs are equal when they build equal
    losses.

    Attributes
    ----------
    method : PairedEmbeddingLossMethod
        The loss, written by value.
    parameters : dict[str, object | None]
        Fields of the loss class; missing fields take their defaults.
    """

    method: PairedEmbeddingLossMethod = PairedEmbeddingLossMethod.INFO_NCE
    parameters: dict[str, object | None] = field(default_factory=dict[str, object | None])

    @override
    def build(self) -> PairedEmbeddingLoss:
        """
        Build the loss.

        Returns
        -------
        PairedEmbeddingLoss
            The loss of the method, with the parameters.

        Raises
        ------
        TypeError
            If method is not a ``PairedEmbeddingLossMethod`` or parameters is not a dictionary.
        """
        ParameterValidator.require_instances(PairedEmbeddingLossMethod, method=self.method)
        ParameterValidator.require_instances(dict, parameters=self.parameters)
        return DataclassInitializer.build(PairedEmbeddingLoss.type_of(self.method), self.parameters)
