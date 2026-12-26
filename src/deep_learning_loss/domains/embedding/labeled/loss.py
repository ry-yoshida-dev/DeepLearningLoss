from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor

from ....loss import Loss
from .method import LabeledEmbeddingLossMethod


class LabeledEmbeddingLoss(Loss, ABC):
    """
    Loss of a batch of embeddings and their class labels, for supervised metric learning.

    The losses pull embeddings of the same label together and push those of different labels apart, comparing every
    pair in the batch, so batches should hold several samples of each label. The embeddings have shape
    ``(batch, features)`` and the labels ``(batch,)``. A batch without a usable pair gives a zero loss.
    """

    @staticmethod
    def type_of(method: LabeledEmbeddingLossMethod) -> type[LabeledEmbeddingLoss]:
        """
        Get the loss class of a method.

        Parameters
        ----------
        method : LabeledEmbeddingLossMethod
            The method.

        Returns
        -------
        type[LabeledEmbeddingLoss]
            The loss class registered under the method.

        Raises
        ------
        LookupError
            If no loss is registered under the method.
        TypeError
            If the loss registered under the method belongs to another family.
        """
        loss_type: type[Loss] = Loss._registered_type(method)
        if not issubclass(loss_type, LabeledEmbeddingLoss):
            raise TypeError(f"{method} names {loss_type.__name__}, which is not a LabeledEmbeddingLoss")
        return loss_type

    def compute(self, embeddings: Tensor, labels: Tensor) -> Tensor:
        """
        Compute the loss of a batch.

        Parameters
        ----------
        embeddings : Tensor
            Embeddings with shape ``(batch, features)``.
        labels : Tensor
            Integer class labels with shape ``(batch,)``.

        Returns
        -------
        Tensor
            The scalar loss.

        Raises
        ------
        TypeError
            If the labels are not integers.
        ValueError
            If the shapes do not match.
        """
        self._require_indices("labels", labels)
        if embeddings.ndim != 2 or labels.shape != embeddings.shape[:1]:
            raise ValueError(
                f"embeddings shape {tuple(embeddings.shape)} must be (batch, features) "
                + f"for labels shape {tuple(labels.shape)} (batch,)"
            )
        return self._compute(embeddings, labels)

    @staticmethod
    def _compute_distances(embeddings: Tensor) -> Tensor:
        squared_norms: Tensor = embeddings.pow(2).sum(dim=1)
        squared_distances: Tensor = (
            squared_norms.unsqueeze(1) + squared_norms.unsqueeze(0) - 2.0 * embeddings @ embeddings.T
        )
        # The floor keeps the gradient of the square root finite for coinciding embeddings.
        return squared_distances.clamp(min=1e-12).sqrt()

    @staticmethod
    def _compute_same_label_mask(labels: Tensor) -> Tensor:
        return labels.unsqueeze(1) == labels.unsqueeze(0)

    @staticmethod
    def _compute_off_diagonal_mask(labels: Tensor) -> Tensor:
        return ~torch.eye(labels.shape[0], dtype=torch.bool, device=labels.device)

    @abstractmethod
    def _compute(self, embeddings: Tensor, labels: Tensor) -> Tensor: ...
