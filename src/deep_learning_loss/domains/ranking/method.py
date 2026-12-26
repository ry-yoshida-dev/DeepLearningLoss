from enum import Enum


class RankingLossMethod(Enum):
    """
    Ranking loss, written by value in a config section.

    Attributes
    ----------
    APPROX_NDCG
        ``ApproxNDCGLoss``: Differentiable NDCG; optimizes the ranking metric directly, weighing the top of the list
        most.
    LAMBDA_RANK
        ``LambdaRankLoss``: Pairwise loss weighted by the NDCG change of each swap; the loss behind LambdaMART, focusing
        on the top.
    LIST_MLE
        ``ListMLELoss``: Listwise likelihood of the full order by relevance; for when the whole order matters.
    LIST_NET
        ``ListNetLoss``: Default listwise ranking loss; matches the softmax of the scores to that of the relevance.
    RANK_NET
        ``RankNetLoss``: Pairwise logistic ranking loss; a simple baseline that orders every pair of items.
    """

    APPROX_NDCG = "approx_ndcg"
    LAMBDA_RANK = "lambda_rank"
    LIST_MLE = "list_mle"
    LIST_NET = "list_net"
    RANK_NET = "rank_net"
