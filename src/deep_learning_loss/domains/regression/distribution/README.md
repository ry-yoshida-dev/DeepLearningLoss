# distribution

## Overview

Scoring rules of predicted distributions. `DistributionLossMethod` names each loss of the family, and `DistributionLossConfig` builds the loss from a config section of a method and its parameters; the presets are in [config/regression/distribution/](../../../config/regression/distribution/).

## Components

| Component | Description |
| --------- | ----------- |
| [`loss.py`](loss.py) | `DistributionLoss`: scoring rules of predicted distributions, and the loss class of each method. |
| [losses/](losses/README.md) | `DistributionLoss` implementations, one per method. |
| [`method.py`](method.py) | `DistributionLossMethod`: the losses of the family, written by value in a config section. |
| [`config.py`](config.py) | `DistributionLossConfig`: a method and its parameters, building the loss. |

## Examples

```python
config = handler.build_dataclass(DistributionLossConfig, "loss")
loss = config.build()
```
