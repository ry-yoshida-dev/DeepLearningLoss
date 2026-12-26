# classification

## Overview

Losses of class logits, against independent yes/no targets, class indices, class probabilities or label sequences.

## Components

| Component | Description |
| --------- | ----------- |
| [binary/](binary/README.md) | `BinaryClassificationLoss`: independent yes/no logits against targets. |
| [multiclass/](multiclass/README.md) | `ClassificationLoss`: class logits against class indices. |
| [soft_label/](soft_label/README.md) | `SoftLabelClassificationLoss`: class logits against target class probabilities. |
| [`ctc.py`](ctc.py) | `CTCLoss`: frame logits against shorter label sequences, without alignment; its preset is [config/classification/ctc.yaml](../../config/classification/ctc.yaml). |
