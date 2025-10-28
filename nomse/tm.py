"""Torch modules for GAN - reusing shared components."""

from shared.discriminators import CNNDiscriminator
from shared.generators import DCGANGenerator

# Aliases for clarity in this module
Generator = DCGANGenerator
Discriminator = CNNDiscriminator

__all__ = ["Generator", "Discriminator"]
