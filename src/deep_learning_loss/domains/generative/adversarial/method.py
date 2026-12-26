from enum import Enum


class AdversarialLossMethod(Enum):
    """
    Adversarial loss, written by value in a config section.

    Attributes
    ----------
    HINGE
        ``HingeAdversarialLoss``: Hinge GAN loss; the usual pairing with spectral normalization.
    LEAST_SQUARES
        ``LeastSquaresAdversarialLoss``: Least-squares GAN loss with smoother gradients; common in image-to-image
        translation.
    NON_SATURATING
        ``NonSaturatingAdversarialLoss``: Default GAN loss; binary cross-entropy on the discriminator logits.
    WASSERSTEIN
        ``WassersteinAdversarialLoss``: Wasserstein GAN loss; the critic needs a Lipschitz constraint such as a gradient
        penalty.
    """

    HINGE = "hinge"
    LEAST_SQUARES = "least_squares"
    NON_SATURATING = "non_saturating"
    WASSERSTEIN = "wasserstein"
