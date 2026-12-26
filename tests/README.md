# tests

## Overview

Unit tests for `deep_learning_loss`, laid out like the package: values against reference formulas or PyTorch, masking, gradients at edge cases, input validation, configs and presets.

## Components

| Component | Description |
| --------- | ----------- |
| [domains/](domains/README.md) | Tests of the losses of each domain. |
| [`test_loss_config.py`](test_loss_config.py) | Family configs build, compare and validate losses, and every family loss is registered under its method. |
| [`test_config_presets.py`](test_config_presets.py) | Every preset builds and holds every parameter at its default. |
| [`test_learning_task.py`](test_learning_task.py) | `LearningTask` covers every loss, and every loss constructs and summarizes. |
