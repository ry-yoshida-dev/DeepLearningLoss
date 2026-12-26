from .config import SoftLabelClassificationLossConfig
from .loss import SoftLabelClassificationLoss
from .losses import SoftLabelCrossEntropyLoss, SoftLabelFocalLoss
from .method import SoftLabelClassificationLossMethod

__all__ = [
    "SoftLabelClassificationLoss",
    "SoftLabelClassificationLossMethod",
    "SoftLabelClassificationLossConfig",
    "SoftLabelCrossEntropyLoss",
    "SoftLabelFocalLoss",
]
