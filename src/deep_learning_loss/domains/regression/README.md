# regression

## Overview

Losses of networks that predict values: the values themselves, a distribution over them, or an ordered rank.

## Components

| Component | Description |
| --------- | ----------- |
| [point/](point/README.md) | `PointLoss`: errors between predicted and target values. |
| [distribution/](distribution/README.md) | `DistributionLoss`: scoring rules of predicted distributions. |
| [ordinal/](ordinal/README.md) | `OrdinalRegressionLoss`: threshold logits against ordered ranks. |
