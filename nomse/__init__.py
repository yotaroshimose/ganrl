"""GAN module for learning perceptual loss without MSE."""

from nomse.callbacks import GANProgressVisualizationCallback, GANVisualizationCallback
from nomse.lm import GANModule
from nomse.tm import Discriminator, Generator

__all__ = [
    "GANModule",
    "Generator",
    "Discriminator",
    "GANVisualizationCallback",
    "GANProgressVisualizationCallback",
]
