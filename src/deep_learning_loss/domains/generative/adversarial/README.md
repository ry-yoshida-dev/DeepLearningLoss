# adversarial

## Overview

Discriminator and generator losses of a GAN. `AdversarialLossMethod` names each loss of the family, and `AdversarialLossConfig` builds the loss from a config section of a method and its parameters; the presets are in [config/generative/adversarial/](../../../config/generative/adversarial/).

## Components

| Component | Description |
| --------- | ----------- |
| [`loss.py`](loss.py) | `AdversarialLoss`: discriminator and generator losses of a GAN, and the loss class of each method. |
| [losses/](losses/README.md) | `AdversarialLoss` implementations, one per method. |
| [`method.py`](method.py) | `AdversarialLossMethod`: the losses of the family, written by value in a config section. |
| [`config.py`](config.py) | `AdversarialLossConfig`: a method and its parameters, building the loss. |

## Examples

```python
config = handler.build_dataclass(AdversarialLossConfig, "loss")
loss = config.build()
```
