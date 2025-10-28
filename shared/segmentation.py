"""Segmentation models."""

import torch
import torch.nn as nn

from shared.blocks import DoubleConv, Down, Up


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
