# segmentation

## Overview

Class probability regions against a class map. `SegmentationLossMethod` names each loss of the family, and `SegmentationLossConfig` builds the loss from a config section of a method and its parameters; the presets are in [config/vision/segmentation/](../../../config/vision/segmentation/).

## Components

| Component | Description |
| --------- | ----------- |
| [`loss.py`](loss.py) | `SegmentationLoss`: class probability regions against a class map, and the loss class of each method. |
| [losses/](losses/README.md) | `SegmentationLoss` implementations, one per method. |
| [`method.py`](method.py) | `SegmentationLossMethod`: the losses of the family, written by value in a config section. |
| [`config.py`](config.py) | `SegmentationLossConfig`: a method and its parameters, building the loss. |

## Examples

```python
config = handler.build_dataclass(SegmentationLossConfig, "loss")
loss = config.build()
```
