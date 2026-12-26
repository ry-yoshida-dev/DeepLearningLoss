from enum import Enum


class ImageLossMethod(Enum):
    """
    Image loss, written by value in a config section.

    Attributes
    ----------
    GRADIENT_DIFFERENCE
        ``GradientDifferenceLoss``: Penalizes differences between image gradient magnitudes; sharpens edges in frame
        prediction and depth estimation.
    SSIM
        ``SSIMLoss``: Structural similarity loss; matches local luminance, contrast and structure as human vision
        perceives them.
    """

    GRADIENT_DIFFERENCE = "gradient_difference"
    SSIM = "ssim"
