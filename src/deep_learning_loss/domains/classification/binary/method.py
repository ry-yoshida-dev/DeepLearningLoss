from enum import Enum


class BinaryClassificationLossMethod(Enum):
    """
    Binary classification loss, written by value in a config section.

    Attributes
    ----------
    ASYMMETRIC
        ``AsymmetricLoss``: Multi-label loss that discards easy negatives; for samples with few positive labels among
        many.
    CROSS_ENTROPY
        ``BinaryCrossEntropyLoss``: Default binary and multi-label classification loss, with an optional positive
        weight.
    FOCAL
        ``BinaryFocalLoss``: Binary cross-entropy that down-weights easy samples; for dense detection and class
        imbalance.
    """

    ASYMMETRIC = "asymmetric"
    CROSS_ENTROPY = "cross_entropy"
    FOCAL = "focal"
