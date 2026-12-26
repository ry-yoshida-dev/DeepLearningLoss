# deep_learning_loss

## Overview

Loss functions grouped by learning domain, then into families by what they compare; the config of each family, which builds a loss from a method and its parameters; YAML presets of every loss; and the guide from learning task to losses.

## Components

| Component | Description |
| --------- | ----------- |
| [`loss.py`](loss.py) | `Loss`: root of every family, with a one-line summary of each loss and the registry of each family's methods. |
| [`elementwise_loss.py`](elementwise_loss.py) | `ElementwiseLoss`: losses defined value by value, with mean and masked mean. |
| [`loss_config.py`](loss_config.py) | `LossConfig`: base of each family's config of a method and its parameters. |
| [`learning_task.py`](learning_task.py) | `LearningTask`: learning tasks and the losses that suit each. |
| [domains/](domains/README.md) | The losses, one folder per learning domain. |
| [config/](config/README.md) | YAML presets of every loss at its defaults, mirroring [domains/](domains/README.md). |
