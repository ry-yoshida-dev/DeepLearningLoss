# paired

## Overview

Two batches of corresponding embeddings. `PairedEmbeddingLossMethod` names each loss of the family, and `PairedEmbeddingLossConfig` builds the loss from a config section of a method and its parameters; the presets are in [config/embedding/paired/](../../../config/embedding/paired/).

## Components

| Component | Description |
| --------- | ----------- |
| [`loss.py`](loss.py) | `PairedEmbeddingLoss`: two batches of corresponding embeddings, and the loss class of each method. |
| [losses/](losses/README.md) | `PairedEmbeddingLoss` implementations, one per method. |
| [`method.py`](method.py) | `PairedEmbeddingLossMethod`: the losses of the family, written by value in a config section. |
| [`config.py`](config.py) | `PairedEmbeddingLossConfig`: a method and its parameters, building the loss. |

## Examples

```python
config = handler.build_dataclass(PairedEmbeddingLossConfig, "loss")
loss = config.build()
```
