from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import override

from .loss import Loss


@dataclass(frozen=True, eq=False)
class LossConfig(ABC):
    """
    A loss of one family and its parameters, as written in a config section.

    Each family's config adds the method, an enum of the family's losses, and the parameters, the fields of the
    method's loss class. The config builds its loss on construction, so invalid parameters fail early, and two configs
    are equal when they build equal losses.
    """

    def __post_init__(self) -> None:
        _ = self.build()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LossConfig) or type(other) is not type(self):
            return NotImplemented
        return self.build() == other.build()

    @override
    def __hash__(self) -> int:
        return hash(self.build())

    @abstractmethod
    def build(self) -> Loss:
        """
        Build the loss.

        Returns
        -------
        Loss
            The loss of the method, with the parameters.
        """
