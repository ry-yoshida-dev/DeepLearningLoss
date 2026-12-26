from .config import BoxRegressionLossConfig
from .loss import BoxRegressionLoss
from .losses import CIoULoss, DIoULoss, GIoULoss, IoULoss
from .method import BoxRegressionLossMethod

__all__ = [
    "BoxRegressionLoss",
    "BoxRegressionLossMethod",
    "BoxRegressionLossConfig",
    "CIoULoss",
    "DIoULoss",
    "GIoULoss",
    "IoULoss",
]
