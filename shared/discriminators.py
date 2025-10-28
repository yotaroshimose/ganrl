"""Discriminator architectures for adversarial training."""

import torch
import torch.nn as nn
from torchvision.models import resnet34


class ResNet34Discriminator(nn.Module):
    """ResNet34-based discriminator for adversarial training."""

    def __init__(self, in_channels: int = 2) -> None:
        """
        Initialize ResNet34 discriminator.

        Args:
            in_channels: Number of input channels (e.g., noisy_image + segmentation concatenated)
        """
        super().__init__()
        # Load pretrained ResNet34 and modify first conv layer for in_channels
        self.resnet = resnet34(pretrained=False)

        # Replace first conv layer to accept in_channels instead of 3
        self.resnet.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )

        # Replace final fc layer for binary classification (real vs fake)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor [B, in_channels, H, W]

        Returns:
            Discriminator logits [B, 1]
        """
        return self.resnet(x)


class CNNDiscriminator(nn.Module):
    """CNN-based discriminator for GAN training on 28x28 images."""

    def __init__(self, in_channels: int = 1, base_channels: int = 64) -> None:
        """
        Initialize CNN discriminator.

        Args:
            in_channels: Number of input channels (1 for grayscale)
            base_channels: Base number of channels for the network
        """
        super().__init__()

        # Input: (batch_size, in_channels, 28, 28)
        # Output: (batch_size, 1)

        self.main: nn.Sequential = nn.Sequential(
            # Input: in_channels x 28 x 28
            nn.Conv2d(in_channels, base_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # State: base_channels x 14 x 14
            nn.Conv2d(
                base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # State: (base_channels * 2) x 7 x 7
            nn.Conv2d(
                base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(base_channels * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # State: (base_channels * 4) x 4 x 4
            nn.Conv2d(base_channels * 4, 1, kernel_size=4, stride=1, padding=0, bias=False),
            # Output: 1 x 1 x 1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through discriminator.

        Args:
            x: Input images of shape (batch_size, in_channels, 28, 28)

        Returns:
            Discriminator logits of shape (batch_size, 1)
        """
        output: torch.Tensor = self.main(x)
        return output.view(-1, 1)
