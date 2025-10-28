"""Lightning module for Flow Matching with separate discriminator training."""

import lightning as L
import torch
import torch.nn as nn

from nomse.tm import Discriminator
from shared.flow import ConditionalFlowMatcher, SimpleUNet


class FlowMatchingModule(L.LightningModule):
    """
    Lightning module for Flow Matching training with separate discriminator.

    Key features:
    - Generator is trained using Flow Matching (stable, no adversarial loss)
    - Discriminator is trained separately (for learning perceptual features)
    - NO adversarial feedback to generator - pure flow matching objective
    """

    def __init__(
        self,
        in_channels: int = 1,
        time_emb_dim: int = 32,
        base_channels: int = 64,
        learning_rate_g: float = 1e-4,
        learning_rate_d: float = 1e-4,
        sigma_min: float = 0.001,
        num_sampling_steps: int = 50,
    ) -> None:
        """
        Initialize Flow Matching module.

        Args:
            in_channels: Number of input channels (1 for grayscale)
            time_emb_dim: Dimension of time embedding
            base_channels: Base number of channels
            learning_rate_g: Learning rate for generator (flow model)
            learning_rate_d: Learning rate for discriminator
            sigma_min: Minimum noise level for flow matching
            num_sampling_steps: Number of steps for sampling
        """
        super().__init__()
        self.save_hyperparameters()

        # Flow matching model (generator)
        velocity_model = SimpleUNet(
            in_channels=in_channels,
            time_emb_dim=time_emb_dim,
            base_channels=base_channels,
        )
        self.flow_matcher = ConditionalFlowMatcher(
            velocity_model=velocity_model,
            sigma_min=sigma_min,
        )

        # Discriminator (trained separately, NOT used for generator training)
        self.discriminator = Discriminator(
            in_channels=in_channels,
            base_channels=base_channels,
        )

        # Hyperparameters
        self.learning_rate_g = learning_rate_g
        self.learning_rate_d = learning_rate_d
        self.num_sampling_steps = num_sampling_steps

        # Loss functions
        self.flow_criterion = nn.MSELoss()
        self.disc_criterion = nn.BCEWithLogitsLoss()

        # Disable automatic optimization
        self.automatic_optimization = False

    def forward(
        self, shape: tuple[int, ...], device: torch.device | None = None
    ) -> torch.Tensor:
        """
        Generate samples using flow matching.

        Args:
            shape: Shape of samples to generate [B, C, H, W]
            device: Device to generate on (defaults to self.device)

        Returns:
            Generated samples
        """
        if device is None:
            device = self.device
        return self.flow_matcher.sample(
            shape=shape, device=device, num_steps=self.num_sampling_steps
        )

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> None:
        """
        Training step.

        IMPORTANT:
        - Generator (flow model) is trained using Flow Matching loss ONLY
        - Discriminator is trained separately on real vs generated samples
        - NO adversarial feedback to generator - completely decoupled training

        Args:
            batch: Tuple of (images, labels)
            batch_idx: Batch index
        """
        real_images, labels = batch
        batch_size = real_images.size(0)
        opt_g: torch.optim.Optimizer
        opt_d: torch.optim.Optimizer

        opt_g, opt_d = self.optimizers()  # type: ignore

        # ---------------------
        # Train Flow Model (Generator)
        # ---------------------
        opt_g.zero_grad()

        # Sample random time steps
        t = torch.rand(batch_size, device=self.device)

        # Sample noise (x0)
        x0 = torch.randn_like(real_images)

        # Compute flow matching loss
        v_pred, v_target = self.flow_matcher(x0, real_images, t)
        flow_loss = self.flow_criterion(v_pred, v_target)

        self.manual_backward(flow_loss)
        opt_g.step()

        # ---------------------
        # Train Discriminator (separate, not used for generator)
        # ---------------------
        opt_d.zero_grad()

        # Real images
        real_pred = self.discriminator(real_images)
        real_labels_d = torch.ones_like(real_pred)
        d_loss_real = self.disc_criterion(real_pred, real_labels_d)

        # Generate fake images (detached - no gradient to generator)
        with torch.no_grad():
            fake_images = self.flow_matcher.sample(
                shape=real_images.shape,
                device=self.device,
                num_steps=self.num_sampling_steps,
            )

        fake_pred = self.discriminator(fake_images)
        fake_labels_d = torch.zeros_like(fake_pred)
        d_loss_fake = self.disc_criterion(fake_pred, fake_labels_d)

        # Total discriminator loss
        d_loss = (d_loss_real + d_loss_fake) / 2
        self.manual_backward(d_loss)
        opt_d.step()

        # Compute metrics
        with torch.no_grad():
            d_acc_real = (torch.sigmoid(real_pred) > 0.5).float().mean()
            d_acc_fake = (torch.sigmoid(fake_pred) < 0.5).float().mean()
            d_acc = (d_acc_real + d_acc_fake) / 2

        # Log metrics
        self.log("train_flow_loss", flow_loss, prog_bar=True)
        self.log("train_d_loss", d_loss, prog_bar=True)
        self.log("train_d_acc", d_acc, prog_bar=True)
        self.log("train_d_acc_real", d_acc_real, prog_bar=False)
        self.log("train_d_acc_fake", d_acc_fake, prog_bar=False)

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> None:
        """
        Validation step.

        Args:
            batch: Tuple of (images, labels)
            batch_idx: Batch index
        """
        real_images, labels = batch
        batch_size = real_images.size(0)

        # Compute flow matching loss
        t = torch.rand(batch_size, device=self.device)
        x0 = torch.randn_like(real_images)
        v_pred, v_target = self.flow_matcher(x0, real_images, t)
        flow_loss = self.flow_criterion(v_pred, v_target)

        # Evaluate discriminator
        real_pred = self.discriminator(real_images)
        real_labels_d = torch.ones_like(real_pred)
        d_loss_real = self.disc_criterion(real_pred, real_labels_d)

        # Generate fake images
        fake_images = self.flow_matcher.sample(
            shape=real_images.shape,
            device=self.device,
            num_steps=self.num_sampling_steps,
        )
        fake_pred = self.discriminator(fake_images)
        fake_labels_d = torch.zeros_like(fake_pred)
        d_loss_fake = self.disc_criterion(fake_pred, fake_labels_d)

        d_loss = (d_loss_real + d_loss_fake) / 2

        # Compute metrics
        d_acc_real = (torch.sigmoid(real_pred) > 0.5).float().mean()
        d_acc_fake = (torch.sigmoid(fake_pred) < 0.5).float().mean()
        d_acc = (d_acc_real + d_acc_fake) / 2

        # Log metrics
        self.log("val_flow_loss", flow_loss, prog_bar=True)
        self.log("val_d_loss", d_loss, prog_bar=True)
        self.log("val_d_acc", d_acc, prog_bar=True)

    def configure_optimizers(self) -> tuple[list[torch.optim.Optimizer], list]:
        """
        Configure optimizers for flow model and discriminator.

        Returns:
            Tuple of optimizer lists
        """
        opt_g = torch.optim.Adam(
            self.flow_matcher.velocity_model.parameters(),
            lr=self.learning_rate_g,
        )
        opt_d = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=self.learning_rate_d,
        )
        return [opt_g, opt_d], []
