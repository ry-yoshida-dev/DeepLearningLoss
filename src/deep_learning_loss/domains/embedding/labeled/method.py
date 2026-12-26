from enum import Enum


class LabeledEmbeddingLossMethod(Enum):
    """
    Labeled embedding loss, written by value in a config section.

    Attributes
    ----------
    CONTRASTIVE
        ``ContrastiveLoss``: Pairwise margin loss; the classic loss for Siamese verification networks.
    MULTI_SIMILARITY
        ``MultiSimilarityLoss``: Pair-weighting loss with hard-pair mining; strong metric learning for retrieval with
        many classes.
    SUPERVISED_CONTRASTIVE
        ``SupervisedContrastiveLoss``: Default metric learning loss; contrasts each embedding with all others of its
        label.
    TRIPLET
        ``TripletLoss``: Batch-hard triplet loss; for retrieval and re-identification.
    """

    CONTRASTIVE = "contrastive"
    MULTI_SIMILARITY = "multi_similarity"
    SUPERVISED_CONTRASTIVE = "supervised_contrastive"
    TRIPLET = "triplet"
