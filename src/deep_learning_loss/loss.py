from __future__ import annotations

import inspect
from enum import Enum
from typing import ClassVar

import torch
from torch import Tensor


class Loss:
    """
    Root of every loss: an objective that maps network outputs and targets to a scalar to minimize.

    Each family below it fixes what the loss compares (values, logits, embeddings, ...), so losses of one family are
    interchangeable.

    A concrete loss of a family names its method in the class statement, such as
    ``class HuberLoss(PointLoss, method=PointLossMethod.HUBER)``, which registers it so that the family's ``type_of``
    finds the loss class of a method written in a config section.
    """

    _types: ClassVar[dict[Enum, type[Loss]]] = {}

    def __init_subclass__(cls, *, method: Enum | None = None, **kwargs: object) -> None:
        """
        Register a concrete loss under the method of its family.

        Parameters
        ----------
        method : Enum | None
            The method of the family's method enum; None for abstract families and losses outside a family.
        **kwargs : object
            Passed on to the parent classes.

        Raises
        ------
        TypeError
            If another loss is already registered under the method.
        """
        super().__init_subclass__(**kwargs)
        if method is None:
            return
        if method in Loss._types:
            raise TypeError(f"{method} already has the loss {Loss._types[method].__name__}")
        Loss._types[method] = cls

    @classmethod
    def summarize(cls) -> str:
        """
        Describe in one paragraph what the loss does and when to choose it.

        Returns
        -------
        str
            The first paragraph of the class docstring, on one line.
        """
        documentation: str | None = inspect.getdoc(cls)
        if documentation is None:
            return cls.__name__
        return " ".join(documentation.split("\n\n")[0].split())

    @staticmethod
    def _registered_type(method: Enum) -> type[Loss]:
        if method not in Loss._types:
            raise LookupError(f"{method} has no registered loss")
        return Loss._types[method]

    @staticmethod
    def _require_same_shape(first_name: str, first: Tensor, second_name: str, second: Tensor) -> None:
        if first.shape != second.shape:
            raise ValueError(
                f"{first_name} shape {tuple(first.shape)} differs from {second_name} shape {tuple(second.shape)}"
            )

    @staticmethod
    def _require_mask(is_included: Tensor, reference_name: str, reference: Tensor) -> None:
        if is_included.dtype != torch.bool:
            raise TypeError(f"is_included must be a boolean tensor, got {is_included.dtype}")
        Loss._require_same_shape("is_included", is_included, reference_name, reference)

    @staticmethod
    def _require_indices(name: str, indices: Tensor) -> None:
        if indices.is_floating_point() or indices.is_complex() or indices.dtype == torch.bool:
            raise TypeError(f"{name} must be an integer tensor, got {indices.dtype}")
