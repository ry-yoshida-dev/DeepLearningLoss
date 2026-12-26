# generative

## Overview

Losses and regularizers of generative models: GAN discriminators and generators, and the VAE prior.

## Components

| Component | Description |
| --------- | ----------- |
| [adversarial/](adversarial/README.md) | `AdversarialLoss`: discriminator and generator losses of a GAN. |
| [gradient_penalty/](gradient_penalty/README.md) | `GradientPenalty`: penalties on the input gradient of a GAN discriminator. |
| [`latent_kl_divergence.py`](latent_kl_divergence.py) | `LatentKLDivergenceLoss`: divergence of a VAE posterior from the standard normal prior; its preset is [config/generative/latent_kl_divergence.yaml](../../config/generative/latent_kl_divergence.yaml). |
