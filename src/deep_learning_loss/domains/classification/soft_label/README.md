# soft_label

## Overview

Class logits against target class probabilities. `SoftLabelClassificationLossMethod` names each loss of the family, and `SoftLabelClassificationLossConfig` builds the loss from a config section of a method and its parameters; the presets are in [config/classification/soft_label/](../../../config/classification/soft_label/).

## Components

| Component | Description |
| --------- | ----------- |
| [`loss.py`](loss.py) | `SoftLabelClassificationLoss`: class logits against target class probabilities, and the loss class of each method. |
| [losses/](losses/README.md) | `SoftLabelClassificationLoss` implementations, one per method. |
| [`method.py`](method.py) | `SoftLabelClassificationLossMethod`: the losses of the family, written by value in a config section. |
| [`config.py`](config.py) | `SoftLabelClassificationLossConfig`: a method and its parameters, building the loss. |

## Examples

```python
config = handler.build_dataclass(SoftLabelClassificationLossConfig, "loss")
loss = config.build()
```
