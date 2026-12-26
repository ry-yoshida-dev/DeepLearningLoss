# domains

## Overview

Losses grouped by learning domain. Each domain holds families of interchangeable losses that compare the same kind of output; a domain with a single family, such as distillation, is that family.

## Components

| Component | Description |
| --------- | ----------- |
| [regression/](regression/README.md) | Losses of predicted values, distributions and ordered ranks. |
| [classification/](classification/README.md) | Losses of class logits against binary, class-index, soft or sequence targets. |
| [vision/](vision/README.md) | Losses of segmentation maps, bounding boxes and images. |
| [embedding/](embedding/README.md) | Losses of embeddings, paired, labeled or against class proxies. |
| [generative/](generative/README.md) | Losses and penalties for GANs and VAEs. |
| [distillation/](distillation/README.md) | `DistillationLoss`: divergence between student and teacher distributions. |
| [ranking/](ranking/README.md) | `RankingLoss`: item scores against graded relevance. |
