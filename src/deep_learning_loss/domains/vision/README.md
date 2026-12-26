# vision

## Overview

Losses specific to images: region overlap of segmentation maps, overlap of bounding boxes, and local image structure.

## Components

| Component | Description |
| --------- | ----------- |
| [segmentation/](segmentation/README.md) | `SegmentationLoss`: class probability regions against a class map. |
| [box_regression/](box_regression/README.md) | `BoxRegressionLoss`: overlap of predicted and target bounding boxes. |
| [image/](image/README.md) | `ImageLoss`: local structure of predicted and target images. |
