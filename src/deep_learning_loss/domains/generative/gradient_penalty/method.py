from enum import Enum


class GradientPenaltyMethod(Enum):
    """
    Gradient penalty, written by value in a config section.

    Attributes
    ----------
    R1
        ``R1GradientPenalty``: Zero-centered penalty on real samples; the standard regularizer of StyleGAN and modern
        GANs.
    WASSERSTEIN
        ``WassersteinGradientPenalty``: One-centered penalty on interpolated samples; the WGAN-GP constraint that keeps
        the critic 1-Lipschitz.
    """

    R1 = "r1"
    WASSERSTEIN = "wasserstein"
