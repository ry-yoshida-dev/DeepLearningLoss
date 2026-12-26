from enum import Enum


class SoftLabelClassificationLossMethod(Enum):
    """
    Soft-label classification loss, written by value in a config section.

    Attributes
    ----------
    CROSS_ENTROPY
        ``SoftLabelCrossEntropyLoss``: Default loss for soft targets; the cross-entropy that Mixup, CutMix and pseudo-
        labeling train with.
    FOCAL
        ``SoftLabelFocalLoss``: Focal loss for soft targets; down-weights well-classified classes under Mixup or label
        noise.
    """

    CROSS_ENTROPY = "cross_entropy"
    FOCAL = "focal"
