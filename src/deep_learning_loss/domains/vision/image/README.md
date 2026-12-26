# image

## Overview

Local structure of predicted and target images. `ImageLossMethod` names each loss of the family, and `ImageLossConfig` builds the loss from a config section of a method and its parameters; the presets are in [config/vision/image/](../../../config/vision/image/).

## Components

| Component | Description |
| --------- | ----------- |
| [`loss.py`](loss.py) | `ImageLoss`: local structure of predicted and target images, and the loss class of each method. |
| [losses/](losses/README.md) | `ImageLoss` implementations, one per method. |
| [`method.py`](method.py) | `ImageLossMethod`: the losses of the family, written by value in a config section. |
| [`config.py`](config.py) | `ImageLossConfig`: a method and its parameters, building the loss. |

## Examples

```python
config = handler.build_dataclass(ImageLossConfig, "loss")
loss = config.build()
```
