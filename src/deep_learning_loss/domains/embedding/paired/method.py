from enum import Enum


class PairedEmbeddingLossMethod(Enum):
    """
    Paired embedding loss, written by value in a config section.

    Attributes
    ----------
    BARLOW_TWINS
        ``BarlowTwinsLoss``: Cross-correlation loss; self-supervised learning without negatives, working with small
        batches.
    INFO_NCE
        ``InfoNCELoss``: Default contrastive loss for paired views; the CLIP loss for aligning two modalities.
    NEGATIVE_COSINE_SIMILARITY
        ``NegativeCosineSimilarityLoss``: Negative cosine similarity of pairs; the BYOL and SimSiam loss, with a
        predictor and stop-gradient.
    NT_XENT
        ``NTXentLoss``: SimCLR contrastive loss; self-supervised learning from two augmentations of each sample.
    SIG_LIP
        ``SigLIPLoss``: Sigmoid pairwise loss for aligning two modalities; scales to large batches better than the CLIP
        softmax.
    VICREG
        ``VICRegLoss``: Variance-invariance-covariance loss; self-supervised learning without negatives or large
        batches.
    """

    BARLOW_TWINS = "barlow_twins"
    INFO_NCE = "info_nce"
    NEGATIVE_COSINE_SIMILARITY = "negative_cosine_similarity"
    NT_XENT = "nt_xent"
    SIG_LIP = "sig_lip"
    VICREG = "vicreg"
