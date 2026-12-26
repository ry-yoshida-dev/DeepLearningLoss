# binary

## Overview

Independent yes/no logits against targets. `BinaryClassificationLossMethod` names each loss of the family, and `BinaryClassificationLossConfig` builds the loss from a config section of a method and its parameters; the presets are in [config/classification/binary/](../../../config/classification/binary/).

## Components

| Component | Description |
| --------- | ----------- |
| [`loss.py`](loss.py) | `BinaryClassificationLoss`: independent yes/no logits against targets, and the loss class of each method. |
| [losses/](losses/README.md) | `BinaryClassificationLoss` implementations, one per method. |
| [`method.py`](method.py) | `BinaryClassificationLossMethod`: the losses of the family, written by value in a config section. |
| [`config.py`](config.py) | `BinaryClassificationLossConfig`: a method and its parameters, building the loss. |

## Examples

```python
config = handler.build_dataclass(BinaryClassificationLossConfig, "loss")
loss = config.build()
```
