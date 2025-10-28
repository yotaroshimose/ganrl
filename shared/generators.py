"""Generator architectures for GAN training."""

import torch
import torch.nn as nn


class DCGANGenerator(nn.Module):
    """DCGAN-style generator that generates 28x28 grayscale images from noise."""

    def __init__(self, latent_dim: int = 100, base_channels: int = 64) -> None:
        """
        Initialize DCGAN Generator.

        Args:
            latent_dim: Dimension of input noise vector
            base_channels: Base number of channels for the network
        """
        super().__init__()
        self.latent_dim: int = latent_dim

        # Input: (batch_size, latent_dim, 1, 1)
        # Output: (batch_size, 1, 28, 28)

        self.main: nn.Sequential = nn.Sequential(
            # Input: latent_dim x 1 x 1
            nn.ConvTranspose2d(
                latent_dim, base_channels * 8, kernel_size=4, stride=1, padding=0, bias=False
            ),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(True),
            # State: (base_channels * 8) x 4 x 4
            nn.ConvTranspose2d(
                base_channels * 8, base_channels * 4, kernel_size=3, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(True),
            # State: (base_channels * 4) x 7 x 7
            nn.ConvTranspose2d(
                base_channels * 4, base_channels * 2, kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(True),
            # State: (base_channels * 2) x 14 x 14
            nn.ConvTranspose2d(
                base_channels * 2, 1, kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.Tanh(),
            # Output: 1 x 28 x 28
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through generator.

        Args:
            z: Input noise tensor of shape (batch_size, latent_dim, 1, 1)

        Returns:
            Generated images of shape (batch_size, 1, 28, 28)
        """
        return self.main(z)
