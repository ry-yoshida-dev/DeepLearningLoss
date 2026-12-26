from enum import Enum


class SegmentationLossMethod(Enum):
    """
    Segmentation loss, written by value in a config section.

    Attributes
    ----------
    DICE
        ``DiceLoss``: Default overlap loss for segmentation; robust to class imbalance, usually added to cross-entropy.
    FOCAL_TVERSKY
        ``FocalTverskyLoss``: Tversky loss that emphasizes poorly segmented classes; for very small, rare structures.
    JACCARD
        ``JaccardLoss``: Soft IoU loss; optimizes the intersection over union that segmentation benchmarks report.
    LOVASZ_SOFTMAX
        ``LovaszSoftmaxLoss``: Convex surrogate of the IoU; optimizes the benchmark metric directly, usually after
        pretraining with cross-entropy.
    TVERSKY
        ``TverskyLoss``: Dice variant weighting false negatives over false positives; favors recall of small structures.
    """

    DICE = "dice"
    FOCAL_TVERSKY = "focal_tversky"
    JACCARD = "jaccard"
    LOVASZ_SOFTMAX = "lovasz_softmax"
    TVERSKY = "tversky"
