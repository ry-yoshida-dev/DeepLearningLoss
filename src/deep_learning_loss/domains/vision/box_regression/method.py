from enum import Enum


class BoxRegressionLossMethod(Enum):
    """
    Box regression loss, written by value in a config section.

    Attributes
    ----------
    CIOU
        ``CIoULoss``: IoU loss with center-distance and aspect-ratio penalties; the usual box loss of YOLO-style
        detectors.
    DIOU
        ``DIoULoss``: IoU loss with a center-distance penalty; converges faster than GIoU, especially for nested boxes.
    GIOU
        ``GIoULoss``: Default box regression loss; IoU loss with a gradient even for boxes that do not overlap.
    IOU
        ``IoULoss``: Plain IoU loss; scale-invariant, but without gradient for boxes that do not overlap.
    """

    CIOU = "ciou"
    DIOU = "diou"
    GIOU = "giou"
    IOU = "iou"
