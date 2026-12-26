# point

## Overview

Errors between predicted and target values. `PointLossMethod` names each loss of the family, and `PointLossConfig` builds the loss from a config section of a method and its parameters; the presets are in [config/regression/point/](../../../config/regression/point/).

## Components

| Component | Description |
| --------- | ----------- |
| [`loss.py`](loss.py) | `PointLoss`: errors between predicted and target values, and the loss class of each method. |
| [losses/](losses/README.md) | `PointLoss` implementations, one per method. |
| [`method.py`](method.py) | `PointLossMethod`: the losses of the family, written by value in a config section. |
| [`config.py`](config.py) | `PointLossConfig`: a method and its parameters, building the loss. |

## Examples

```python
config = handler.build_dataclass(PointLossConfig, "loss")
loss = config.build()
```
