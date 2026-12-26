from .config import OrdinalRegressionLossConfig
from .loss import OrdinalRegressionLoss
from .losses import CORALLoss, CORNLoss
from .method import OrdinalRegressionLossMethod

__all__ = [
    "OrdinalRegressionLoss",
    "OrdinalRegressionLossMethod",
    "OrdinalRegressionLossConfig",
    "CORALLoss",
    "CORNLoss",
]
