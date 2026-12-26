# embedding

## Overview

Losses that shape an embedding space, for self-supervised, metric and cross-modal learning.

## Components

| Component | Description |
| --------- | ----------- |
| [paired/](paired/README.md) | `PairedEmbeddingLoss`: two batches of corresponding embeddings. |
| [labeled/](labeled/README.md) | `LabeledEmbeddingLoss`: embeddings with class labels. |
| [proxy/](proxy/README.md) | `ProxyEmbeddingLoss`: labeled embeddings against learnable class proxies. |
