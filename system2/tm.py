"""Torch modules containing model architectures for adversarial segmentation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34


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


class UNet(nn.Module):
    """U-Net architecture for image segmentation."""

    def __init__(
        self, in_channels: int = 1, out_channels: int = 1, base_channels: int = 64
    ) -> None:
        """
        Initialize U-Net model.

        Args:
            in_channels: Number of input channels (1 for grayscale)
            out_channels: Number of output channels (1 for binary segmentation)
            base_channels: Number of channels in the first layer
        """
        super().__init__()
        self.in_channels: int = in_channels
        self.out_channels: int = out_channels

        # Encoder (downsampling path)
        self.inc: DoubleConv = DoubleConv(in_channels, base_channels)
        self.down1: Down = Down(base_channels, base_channels * 2)
        self.down2: Down = Down(base_channels * 2, base_channels * 4)
        self.down3: Down = Down(base_channels * 4, base_channels * 8)
        self.down4: Down = Down(base_channels * 8, base_channels * 16)

        # Decoder (upsampling path)
        self.up1: Up = Up(base_channels * 16, base_channels * 8)
        self.up2: Up = Up(base_channels * 8, base_channels * 4)
        self.up3: Up = Up(base_channels * 4, base_channels * 2)
        self.up4: Up = Up(base_channels * 2, base_channels)

        # Output layer
        self.outc: nn.Conv2d = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through U-Net.

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Output tensor of shape (B, out_channels, H, W)
        """
        # Encoder
        x1: torch.Tensor = self.inc(x)
        x2: torch.Tensor = self.down1(x1)
        x3: torch.Tensor = self.down2(x2)
        x4: torch.Tensor = self.down3(x3)
        x5: torch.Tensor = self.down4(x4)

        # Decoder with skip connections
        y4: torch.Tensor = self.up1(x5, x4)
        y3: torch.Tensor = self.up2(y4, x3)
        y2: torch.Tensor = self.up3(y3, x2)
        y1: torch.Tensor = self.up4(y2, x1)

        # Output
        logits: torch.Tensor = self.outc(y1)
        return logits


class ResNet34Discriminator(nn.Module):
    """ResNet34-based discriminator for adversarial training."""

    def __init__(self, in_channels: int = 2) -> None:
        """
        Initialize ResNet34 discriminator.

        Args:
            in_channels: Number of input channels (noisy_image + segmentation concatenated)
        """
        super().__init__()
        # Load pretrained ResNet34 and modify first conv layer for 2 channels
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
            x: Concatenated input (noisy_image + segmentation) [B, 2, H, W]

        Returns:
            Discriminator logits [B, 1]
        """
        return self.resnet(x)
