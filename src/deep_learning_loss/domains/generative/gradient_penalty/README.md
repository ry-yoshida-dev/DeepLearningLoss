# gradient_penalty

## Overview

Penalties on the input gradient of a GAN discriminator. `GradientPenaltyMethod` names each loss of the family, and `GradientPenaltyConfig` builds the loss from a config section of a method and its parameters; the presets are in [config/generative/gradient_penalty/](../../../config/generative/gradient_penalty/).

## Components

| Component | Description |
| --------- | ----------- |
| [`penalty.py`](penalty.py) | `GradientPenalty`: penalties on the input gradient of a GAN discriminator, and the loss class of each method. |
| [penalties/](penalties/README.md) | `GradientPenalty` implementations, one per method. |
| [`method.py`](method.py) | `GradientPenaltyMethod`: the losses of the family, written by value in a config section. |
| [`config.py`](config.py) | `GradientPenaltyConfig`: a method and its parameters, building the loss. |

## Examples

```python
config = handler.build_dataclass(GradientPenaltyConfig, "loss")
loss = config.build()
```
