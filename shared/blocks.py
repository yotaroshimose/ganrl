"""Common building blocks for neural networks."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Double convolution block for U-Net."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """
        Initialize double convolution block.

        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
        """
        super().__init__()
        self.double_conv: nn.Sequential = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor

        Returns:
            Output tensor after double convolution
        """
        return self.double_conv(x)


class Down(nn.Module):
    """Downsampling block for U-Net."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """
        Initialize downsampling block.

        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
        """
        super().__init__()
        self.maxpool_conv: nn.Sequential = nn.Sequential(
            nn.MaxPool2d(2), DoubleConv(in_channels, out_channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor

        Returns:
            Output tensor after downsampling
        """
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upsampling block for U-Net."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """
        Initialize upsampling block.

        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
        """
        super().__init__()
        self.up: nn.ConvTranspose2d = nn.ConvTranspose2d(
            in_channels, in_channels // 2, kernel_size=2, stride=2
        )
        self.conv: DoubleConv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with skip connection.

        Args:
            x1: Input tensor from previous layer
            x2: Skip connection tensor from encoder

        Returns:
            Output tensor after upsampling and concatenation
        """
        x1 = self.up(x1)

        # Handle size mismatch (if input size is not divisible by 16)
        diff_y: int = x2.size()[2] - x1.size()[2]
        diff_x: int = x2.size()[3] - x1.size()[3]

        x1 = F.pad(
            x1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2]
        )

        # Concatenate along channel dimension
        x: torch.Tensor = torch.cat([x2, x1], dim=1)
        return self.conv(x)


def weights_init_dcgan(m: nn.Module) -> None:
    """
    Custom weights initialization for DCGAN-style networks.

    This follows the DCGAN paper recommendations.

    Args:
        m: PyTorch module
    """
    classname: str = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)  # type: ignore
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)  # type: ignore
        nn.init.constant_(m.bias.data, 0)  # type: ignore
