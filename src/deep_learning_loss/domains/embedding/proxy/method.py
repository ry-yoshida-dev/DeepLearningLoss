from enum import Enum


class ProxyEmbeddingLossMethod(Enum):
    """
    Proxy embedding loss, written by value in a config section.

    Attributes
    ----------
    ANCHOR
        ``ProxyAnchorLoss``: Proxy loss that weighs each sample by its hardness; fast-converging metric learning for
        image retrieval.
    ARC_FACE
        ``ArcFaceLoss``: Default proxy loss; additive angular margin softmax, the standard for face recognition.
    COS_FACE
        ``CosFaceLoss``: Additive cosine margin softmax; simpler than ArcFace and as strong for face recognition.
    """

    ANCHOR = "anchor"
    ARC_FACE = "arc_face"
    COS_FACE = "cos_face"
