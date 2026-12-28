# DeepLearningLoss

## Overview

DeepLearningLoss provides typed PyTorch loss functions, validated at construction and on every call, and tells you which losses suit a learning task. Losses are grouped into families by what they compare, so the losses of one family are interchangeable behind the same method, and each family's config builds any of its losses from a method and its parameters written in a Hydra config section, with a YAML preset of every loss at its defaults.

| Domain | Families, each with its config | Typical tasks |
| ------ | ------------------------------ | ------------- |
| [Regression](src/deep_learning_loss/domains/regression/README.md) | Point, distribution, ordinal regression | Regression, forecasting, reconstruction, counts, ratings |
| [Classification](src/deep_learning_loss/domains/classification/README.md) | Binary, multiclass, soft-label; `CTCLoss` for sequence alignment | Binary, multiclass and multi-label classification, transcription |
| [Vision](src/deep_learning_loss/domains/vision/README.md) | Segmentation, box regression, image | Semantic segmentation, object detection, image restoration |
| [Embedding](src/deep_learning_loss/domains/embedding/README.md) | Paired, labeled, proxy | Self-supervised and metric learning, retrieval, face recognition |
| [Generative](src/deep_learning_loss/domains/generative/README.md) | Adversarial, gradient penalty; `LatentKLDivergenceLoss` for the VAE prior | GANs, variational autoencoders |
| [Distillation](src/deep_learning_loss/domains/distillation/README.md) | Distillation | Knowledge distillation |
| [Ranking](src/deep_learning_loss/domains/ranking/README.md) | Ranking | Learning to rank |

## Installation

```bash
uv pip install deep-learning-loss --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

## Usage

Find the losses that suit a task, the usual default first:

```python
from deep_learning_loss import DiceLoss, LearningTask

print(LearningTask.MULTI_LABEL_CLASSIFICATION.describe())
# MULTI_LABEL_CLASSIFICATION:
# - BinaryCrossEntropyLoss: Default binary and multi-label classification loss, with an optional positive weight.
# - AsymmetricLoss: Multi-label loss that discards easy negatives; for samples with few positive labels among many.
# - BinaryFocalLoss: Binary cross-entropy that down-weights easy samples; for dense detection and class imbalance.

LearningTask.find(DiceLoss)  # [LearningTask.SEMANTIC_SEGMENTATION]
```

Compute a loss:

```python
import torch

from deep_learning_loss import CrossEntropyLoss, DiceLoss, GaussianNLLLoss, GIoULoss, HuberLoss

predictions, targets = torch.randn(32, 24), torch.randn(32, 24)
loss = HuberLoss(delta=0.5).compute(predictions, targets)
loss = HuberLoss().compute_masked(predictions, targets, is_included=~targets.isnan())

logits, indices = torch.randn(8, 3, 64, 64), torch.randint(0, 3, (8, 64, 64))
loss = CrossEntropyLoss().compute(logits, indices, class_weights=torch.tensor([0.2, 1.0, 3.0]))
loss = loss + DiceLoss().compute(logits, indices)

parameters = torch.randn(32, 24, 2)  # (mean, raw scale) for each target value
loss = GaussianNLLLoss().compute(parameters, targets)
point_forecast = GaussianNLLLoss().compute_mean(parameters)

target_boxes = torch.tensor([[10.0, 20.0, 50.0, 80.0], [0.0, 0.0, 30.0, 30.0]])  # (x_min, y_min, x_max, y_max)
loss = GIoULoss().compute_masked(target_boxes + 5.0, target_boxes, is_included=torch.tensor([True, False]))
```

Build a loss from a config section, such as a preset copied from [config/](src/deep_learning_loss/config/README.md):

```python
from dictconfig_handler import DictConfigHandler
from omegaconf import OmegaConf

from deep_learning_loss import PointLossConfig, PointLossMethod

cfg = OmegaConf.create({"loss": {"method": "huber", "parameters": {"delta": 0.5}}})
loss = DictConfigHandler(cfg).build_dataclass(PointLossConfig, "loss").build()  # HuberLoss(delta=0.5)
loss = PointLossConfig(PointLossMethod.PINBALL, {"level": 0.9}).build()
```
