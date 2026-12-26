from enum import Enum


class DistillationLossMethod(Enum):
    """
    Distillation loss, written by value in a config section.

    Attributes
    ----------
    JENSEN_SHANNON_DIVERGENCE
        ``JensenShannonDivergenceLoss``: Symmetric, bounded distillation loss; also suits mutual learning between peers.
    KL_DIVERGENCE
        ``KLDivergenceLoss``: Default distillation loss; the student covers every class the teacher deems plausible.
    REVERSE_KL_DIVERGENCE
        ``ReverseKLDivergenceLoss``: Mode-seeking distillation; a small student concentrates on the teacher's main
        modes.
    """

    JENSEN_SHANNON_DIVERGENCE = "jensen_shannon_divergence"
    KL_DIVERGENCE = "kl_divergence"
    REVERSE_KL_DIVERGENCE = "reverse_kl_divergence"
