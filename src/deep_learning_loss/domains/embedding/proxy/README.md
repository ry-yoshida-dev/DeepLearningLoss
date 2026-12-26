# proxy

## Overview

Labeled embeddings against learnable class proxies. `ProxyEmbeddingLossMethod` names each loss of the family, and `ProxyEmbeddingLossConfig` builds the loss from a config section of a method and its parameters; the presets are in [config/embedding/proxy/](../../../config/embedding/proxy/).

## Components

| Component | Description |
| --------- | ----------- |
| [`loss.py`](loss.py) | `ProxyEmbeddingLoss`: labeled embeddings against learnable class proxies, and the loss class of each method. |
| [losses/](losses/README.md) | `ProxyEmbeddingLoss` implementations, one per method. |
| [`method.py`](method.py) | `ProxyEmbeddingLossMethod`: the losses of the family, written by value in a config section. |
| [`config.py`](config.py) | `ProxyEmbeddingLossConfig`: a method and its parameters, building the loss. |

## Examples

```python
config = handler.build_dataclass(ProxyEmbeddingLossConfig, "loss")
loss = config.build()
```
