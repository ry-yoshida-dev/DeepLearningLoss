from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer
from parameter_validator import ParameterValidator

from ....loss_config import LossConfig
from .loss import LabeledEmbeddingLoss
from .method import LabeledEmbeddingLossMethod


@dataclass(frozen=True, eq=False)
class LabeledEmbeddingLossConfig(LossConfig):
    """
    A labeled embedding loss and its parameters, as written in a config section.

    Builds from a section such as ``{method: supervised_contrastive, parameters: {}}`` through DataclassInitializer or
    DictConfigHandler. The parameters are validated on construction, and two configs are equal when they build equal
    losses.

    Attributes
    ----------
    method : LabeledEmbeddingLossMethod
        The loss, written by value.
    parameters : dict[str, object | None]
        Fields of the loss class; missing fields take their defaults.
    """

    method: LabeledEmbeddingLossMethod = LabeledEmbeddingLossMethod.SUPERVISED_CONTRASTIVE
    parameters: dict[str, object | None] = field(default_factory=dict[str, object | None])

    @override
    def build(self) -> LabeledEmbeddingLoss:
        """
        Build the loss.

        Returns
        -------
        LabeledEmbeddingLoss
            The loss of the method, with the parameters.

        Raises
        ------
        TypeError
            If method is not a ``LabeledEmbeddingLossMethod`` or parameters is not a dictionary.
        """
        ParameterValidator.require_instances(LabeledEmbeddingLossMethod, method=self.method)
        ParameterValidator.require_instances(dict, parameters=self.parameters)
        return DataclassInitializer.build(LabeledEmbeddingLoss.type_of(self.method), self.parameters)
