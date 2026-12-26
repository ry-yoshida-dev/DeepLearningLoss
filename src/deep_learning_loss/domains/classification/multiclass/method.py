from enum import Enum


class ClassificationLossMethod(Enum):
    """
    Multiclass classification loss, written by value in a config section.

    Attributes
    ----------
    CROSS_ENTROPY
        ``CrossEntropyLoss``: Default multiclass classification loss, with optional label smoothing.
    FOCAL
        ``FocalLoss``: Cross-entropy that down-weights easy samples; for class imbalance.
    GENERALIZED_CROSS_ENTROPY
        ``GeneralizedCrossEntropyLoss``: Cross-entropy robust to noisy labels, between cross-entropy and MAE.
    HINGE
        ``MulticlassHingeLoss``: SVM-style margin loss on class scores.
    POLY1
        ``Poly1Loss``: Cross-entropy plus a linear term; a drop-in replacement that often improves accuracy.
    """

    CROSS_ENTROPY = "cross_entropy"
    FOCAL = "focal"
    GENERALIZED_CROSS_ENTROPY = "generalized_cross_entropy"
    HINGE = "hinge"
    POLY1 = "poly1"
