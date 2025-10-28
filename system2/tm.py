"""Torch modules containing model architectures for adversarial segmentation.

This module now imports from shared components to avoid code duplication.
"""

# Import shared components
from shared.discriminators import ResNet34Discriminator
from shared.segmentation import UNet

# Re-export for backward compatibility
__all__ = ["UNet", "ResNet34Discriminator"]
