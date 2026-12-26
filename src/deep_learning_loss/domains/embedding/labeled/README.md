# labeled

## Overview

Embeddings with class labels. `LabeledEmbeddingLossMethod` names each loss of the family, and `LabeledEmbeddingLossConfig` builds the loss from a config section of a method and its parameters; the presets are in [config/embedding/labeled/](../../../config/embedding/labeled/).

## Components

| Component | Description |
| --------- | ----------- |
| [`loss.py`](loss.py) | `LabeledEmbeddingLoss`: embeddings with class labels, and the loss class of each method. |
| [losses/](losses/README.md) | `LabeledEmbeddingLoss` implementations, one per method. |
| [`method.py`](method.py) | `LabeledEmbeddingLossMethod`: the losses of the family, written by value in a config section. |
| [`config.py`](config.py) | `LabeledEmbeddingLossConfig`: a method and its parameters, building the loss. |

## Examples

```python
config = handler.build_dataclass(LabeledEmbeddingLossConfig, "loss")
loss = config.build()
```
