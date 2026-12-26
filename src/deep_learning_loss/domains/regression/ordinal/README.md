# ordinal

## Overview

Threshold logits against ordered ranks. `OrdinalRegressionLossMethod` names each loss of the family, and `OrdinalRegressionLossConfig` builds the loss from a config section of a method and its parameters; the presets are in [config/regression/ordinal/](../../../config/regression/ordinal/).

## Components

| Component | Description |
| --------- | ----------- |
| [`loss.py`](loss.py) | `OrdinalRegressionLoss`: threshold logits against ordered ranks, and the loss class of each method. |
| [losses/](losses/README.md) | `OrdinalRegressionLoss` implementations, one per method. |
| [`method.py`](method.py) | `OrdinalRegressionLossMethod`: the losses of the family, written by value in a config section. |
| [`config.py`](config.py) | `OrdinalRegressionLossConfig`: a method and its parameters, building the loss. |

## Examples

```python
config = handler.build_dataclass(OrdinalRegressionLossConfig, "loss")
loss = config.build()
```
