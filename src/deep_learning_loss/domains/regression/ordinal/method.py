from enum import Enum


class OrdinalRegressionLossMethod(Enum):
    """
    Ordinal regression loss, written by value in a config section.

    Attributes
    ----------
    CORAL
        ``CORALLoss``: Default ordinal loss; one binary task per threshold, consistent when the logits share their
        weights.
    CORN
        ``CORNLoss``: Conditional ordinal loss; consistent ranks with any output layer, often more accurate than CORAL.
    """

    CORAL = "coral"
    CORN = "corn"
