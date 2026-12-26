# multiclass

## Overview

Class logits against class indices. `ClassificationLossMethod` names each loss of the family, and `ClassificationLossConfig` builds the loss from a config section of a method and its parameters; the presets are in [config/classification/multiclass/](../../../config/classification/multiclass/).

## Components

| Component | Description |
| --------- | ----------- |
| [`loss.py`](loss.py) | `ClassificationLoss`: class logits against class indices, and the loss class of each method. |
| [losses/](losses/README.md) | `ClassificationLoss` implementations, one per method. |
| [`method.py`](method.py) | `ClassificationLossMethod`: the losses of the family, written by value in a config section. |
| [`config.py`](config.py) | `ClassificationLossConfig`: a method and its parameters, building the loss. |

## Examples

```python
config = handler.build_dataclass(ClassificationLossConfig, "loss")
loss = config.build()
```
