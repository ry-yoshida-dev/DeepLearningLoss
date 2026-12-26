# distillation

## Overview

Divergence between student and teacher distributions. `DistillationLossMethod` names each loss of the family, and `DistillationLossConfig` builds the loss from a config section of a method and its parameters; the presets are in [config/distillation/](../../config/distillation/).

## Components

| Component | Description |
| --------- | ----------- |
| [`loss.py`](loss.py) | `DistillationLoss`: divergence between student and teacher distributions, and the loss class of each method. |
| [losses/](losses/README.md) | `DistillationLoss` implementations, one per method. |
| [`method.py`](method.py) | `DistillationLossMethod`: the losses of the family, written by value in a config section. |
| [`config.py`](config.py) | `DistillationLossConfig`: a method and its parameters, building the loss. |

## Examples

```python
config = handler.build_dataclass(DistillationLossConfig, "loss")
loss = config.build()
```
