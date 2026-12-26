# box_regression

## Overview

Overlap of predicted and target bounding boxes. `BoxRegressionLossMethod` names each loss of the family, and `BoxRegressionLossConfig` builds the loss from a config section of a method and its parameters; the presets are in [config/vision/box_regression/](../../../config/vision/box_regression/).

## Components

| Component | Description |
| --------- | ----------- |
| [`loss.py`](loss.py) | `BoxRegressionLoss`: overlap of predicted and target bounding boxes, and the loss class of each method. |
| [losses/](losses/README.md) | `BoxRegressionLoss` implementations, one per method. |
| [`method.py`](method.py) | `BoxRegressionLossMethod`: the losses of the family, written by value in a config section. |
| [`config.py`](config.py) | `BoxRegressionLossConfig`: a method and its parameters, building the loss. |

## Examples

```python
config = handler.build_dataclass(BoxRegressionLossConfig, "loss")
loss = config.build()
```
