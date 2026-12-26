# ranking

## Overview

Item scores against graded relevance. `RankingLossMethod` names each loss of the family, and `RankingLossConfig` builds the loss from a config section of a method and its parameters; the presets are in [config/ranking/](../../config/ranking/).

## Components

| Component | Description |
| --------- | ----------- |
| [`loss.py`](loss.py) | `RankingLoss`: item scores against graded relevance, and the loss class of each method. |
| [losses/](losses/README.md) | `RankingLoss` implementations, one per method. |
| [`method.py`](method.py) | `RankingLossMethod`: the losses of the family, written by value in a config section. |
| [`config.py`](config.py) | `RankingLossConfig`: a method and its parameters, building the loss. |

## Examples

```python
config = handler.build_dataclass(RankingLossConfig, "loss")
loss = config.build()
```
