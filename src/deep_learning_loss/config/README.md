# config

## Overview

YAML presets holding every parameter at its default, one per loss, laid out like [domains/](../domains/README.md): one folder per domain, one folder per family inside it, and one preset per method named after its value.

A family preset names the method and its parameters and builds the family's config, such as `PointLossConfig`. A loss outside any family, `CTCLoss` or `LatentKLDivergenceLoss`, has a preset of its fields that builds the loss itself. Copy a preset into an application config to change it.

## Components

| Component | Presets |
| --------- | ------- |
| [regression/](regression) | One per `PointLossMethod`, `DistributionLossMethod` and `OrdinalRegressionLossMethod` |
| [classification/](classification) | One per `BinaryClassificationLossMethod`, `ClassificationLossMethod` and `SoftLabelClassificationLossMethod`, and `CTCLoss` |
| [vision/](vision) | One per `SegmentationLossMethod`, `BoxRegressionLossMethod` and `ImageLossMethod` |
| [embedding/](embedding) | One per `PairedEmbeddingLossMethod`, `LabeledEmbeddingLossMethod` and `ProxyEmbeddingLossMethod` |
| [generative/](generative) | One per `AdversarialLossMethod` and `GradientPenaltyMethod`, and `LatentKLDivergenceLoss` |
| [distillation/](distillation) | One per `DistillationLossMethod` |
| [ranking/](ranking) | One per `RankingLossMethod` |

## Examples

```yaml
loss:
  method: huber
  parameters:
    delta: 0.5
```

```python
loss = DictConfigHandler(cfg).build_dataclass(PointLossConfig, "loss").build()
```
