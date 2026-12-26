from .config import ProxyEmbeddingLossConfig
from .loss import ProxyEmbeddingLoss
from .losses import ArcFaceLoss, CosFaceLoss, ProxyAnchorLoss
from .method import ProxyEmbeddingLossMethod

__all__ = [
    "ProxyEmbeddingLoss",
    "ProxyEmbeddingLossMethod",
    "ProxyEmbeddingLossConfig",
    "ProxyAnchorLoss",
    "ArcFaceLoss",
    "CosFaceLoss",
]
