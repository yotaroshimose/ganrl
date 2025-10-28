"""Lightning module for GAN training without supervised loss."""

import lightning as L
import torch
import torch.nn as nn

from nomse.tm import Discriminator, Generator
from shared.blocks import weights_init_dcgan


class GANModule(L.LightningModule):
    """Lightning module for GAN training - learning perceptual loss without MSE."""

    def __init__(
        self,
        latent_dim: int = 100,
        base_channels: int = 64,
        learning_rate_g: float = 2e-4,
        learning_rate_d: float = 1e-4,
        beta1: float = 0.5,
        d_update_frequency: int = 4,
    ) -> None:
        """
        Initialize GAN module.

        Args:
            latent_dim: Dimension of noise vector
            base_channels: Base number of channels in networks
            learning_rate_g: Learning rate for generator
            learning_rate_d: Learning rate for discriminator (slower than generator)
            beta1: Beta1 parameter for Adam optimizer
            d_update_frequency: Update discriminator once every N steps (default: 3)
        """
        super().__init__()
        self.save_hyperparameters()

        # Generator: noise -> 28x28 grayscale image
        self.generator: Generator = Generator(
            latent_dim=latent_dim,
            base_channels=base_channels,
        )

        # Discriminator: 28x28 image -> real/fake logit
        self.discriminator: Discriminator = Discriminator(
            in_channels=1,
            base_channels=base_channels,
        )

        # Initialize weights following DCGAN recommendations
        self.generator.apply(weights_init_dcgan)
        self.discriminator.apply(weights_init_dcgan)

        # Hyperparameters
        self.latent_dim: int = latent_dim
        self.learning_rate_g: float = learning_rate_g
        self.learning_rate_d: float = learning_rate_d
        self.beta1: float = beta1
        self.d_update_frequency: int = d_update_frequency

        # Loss function
        self.criterion: nn.BCEWithLogitsLoss = nn.BCEWithLogitsLoss()

        # Disable automatic optimization for GAN training
        self.automatic_optimization = False

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through generator.

        Args:
            z: Noise tensor of shape (batch_size, latent_dim, 1, 1)

        Returns:
            Generated images
        """
        return self.generator(z)

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> None:
        """
        Training step with adversarial training.

        IMPORTANT:
        - NO supervised loss on generator - only adversarial feedback.
        - Discriminator is updated only once every d_update_frequency steps.
        - Generator is updated every step.

        Args:
            batch: Tuple of (images, labels)
            batch_idx: Batch index
        """
        real_images: torch.Tensor
        labels: torch.Tensor
        opt_g: torch.optim.Optimizer
        opt_d: torch.optim.Optimizer

        real_images, labels = batch
        batch_size: int = real_images.size(0)

        opt_g, opt_d = self.optimizers()  # type: ignore

        # ---------------------
        # Train Discriminator (only once every d_update_frequency steps)
        # ---------------------
        update_discriminator: bool = batch_idx % self.d_update_frequency == 0

        if update_discriminator:
            opt_d.zero_grad()

            # Real images
            real_pred: torch.Tensor = self.discriminator(real_images)
            real_labels: torch.Tensor = torch.ones_like(real_pred)
            d_loss_real: torch.Tensor = self.criterion(real_pred, real_labels)

            # Fake images
            noise: torch.Tensor = torch.randn(
                batch_size, self.latent_dim, 1, 1, device=self.device
            )
            fake_images: torch.Tensor = self.generator(noise)
            fake_pred: torch.Tensor = self.discriminator(fake_images.detach())
            fake_labels: torch.Tensor = torch.zeros_like(fake_pred)
            d_loss_fake: torch.Tensor = self.criterion(fake_pred, fake_labels)

            # Total discriminator loss
            d_loss: torch.Tensor = (d_loss_real + d_loss_fake) / 2
            self.manual_backward(d_loss)
            opt_d.step()
        else:
            # Compute discriminator outputs for metrics but don't update
            with torch.no_grad():
                real_pred: torch.Tensor = self.discriminator(real_images)
                noise: torch.Tensor = torch.randn(
                    batch_size, self.latent_dim, 1, 1, device=self.device
                )
                fake_images: torch.Tensor = self.generator(noise)
                fake_pred: torch.Tensor = self.discriminator(fake_images.detach())

                real_labels: torch.Tensor = torch.ones_like(real_pred)
                fake_labels: torch.Tensor = torch.zeros_like(fake_pred)
                d_loss_real: torch.Tensor = self.criterion(real_pred, real_labels)
                d_loss_fake: torch.Tensor = self.criterion(fake_pred, fake_labels)
                d_loss: torch.Tensor = (d_loss_real + d_loss_fake) / 2

        # ---------------------
        # Train Generator
        # ---------------------
        opt_g.zero_grad()

        # Generate new noise for generator training
        noise: torch.Tensor = torch.randn(
            batch_size, self.latent_dim, 1, 1, device=self.device
        )
        fake_images: torch.Tensor = self.generator(noise)

        # Adversarial loss: fool the discriminator
        # NO supervised loss - generator only learns from discriminator feedback
        gen_pred: torch.Tensor = self.discriminator(fake_images)
        gen_labels: torch.Tensor = torch.ones_like(gen_pred)
        g_loss: torch.Tensor = self.criterion(gen_pred, gen_labels)

        self.manual_backward(g_loss)
        opt_g.step()

        # Compute metrics
        with torch.no_grad():
            # Discriminator accuracy on real images
            d_acc_real: torch.Tensor = (torch.sigmoid(real_pred) > 0.5).float().mean()
            # Discriminator accuracy on fake images
            d_acc_fake: torch.Tensor = (torch.sigmoid(fake_pred) < 0.5).float().mean()
            # Overall discriminator accuracy
            d_acc: torch.Tensor = (d_acc_real + d_acc_fake) / 2

        # Log metrics
        self.log("train_g_loss", g_loss, prog_bar=True)
        self.log("train_d_loss", d_loss, prog_bar=True)
        self.log("train_d_acc", d_acc, prog_bar=True)
        self.log("train_d_acc_real", d_acc_real, prog_bar=False)
        self.log("train_d_acc_fake", d_acc_fake, prog_bar=False)
        self.log("d_updated", float(update_discriminator), prog_bar=False)

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> None:
        """
        Validation step - evaluate discriminator on real images.

        Args:
            batch: Tuple of (images, labels)
            batch_idx: Batch index
        """
        real_images: torch.Tensor
        labels: torch.Tensor
        real_images, labels = batch
        batch_size: int = real_images.size(0)

        # Evaluate discriminator on real images
        real_pred: torch.Tensor = self.discriminator(real_images)
        real_labels: torch.Tensor = torch.ones_like(real_pred)
        d_loss_real: torch.Tensor = self.criterion(real_pred, real_labels)

        # Generate fake images
        noise: torch.Tensor = torch.randn(
            batch_size, self.latent_dim, 1, 1, device=self.device
        )
        fake_images: torch.Tensor = self.generator(noise)
        fake_pred: torch.Tensor = self.discriminator(fake_images)
        fake_labels: torch.Tensor = torch.zeros_like(fake_pred)
        d_loss_fake: torch.Tensor = self.criterion(fake_pred, fake_labels)

        # Discriminator loss
        d_loss: torch.Tensor = (d_loss_real + d_loss_fake) / 2

        # Generator loss (adversarial only)
        gen_pred: torch.Tensor = self.discriminator(fake_images)
        gen_labels: torch.Tensor = torch.ones_like(gen_pred)
        g_loss: torch.Tensor = self.criterion(gen_pred, gen_labels)

        # Compute metrics
        d_acc_real: torch.Tensor = (torch.sigmoid(real_pred) > 0.5).float().mean()
        d_acc_fake: torch.Tensor = (torch.sigmoid(fake_pred) < 0.5).float().mean()
        d_acc: torch.Tensor = (d_acc_real + d_acc_fake) / 2

        # Log metrics
        self.log("val_g_loss", g_loss, prog_bar=True)
        self.log("val_d_loss", d_loss, prog_bar=True)
        self.log("val_d_acc", d_acc, prog_bar=True)

    def configure_optimizers(self) -> tuple[list[torch.optim.Optimizer], list]:
        """
        Configure optimizers for generator and discriminator.

        Discriminator uses slower learning rate to prevent it from overpowering generator.

        Returns:
            Tuple of optimizer lists
        """
        opt_g: torch.optim.Adam = torch.optim.Adam(
            self.generator.parameters(),
            lr=self.learning_rate_g,
            betas=(self.beta1, 0.999),
        )
        opt_d: torch.optim.Adam = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=self.learning_rate_d,  # Slower learning rate for discriminator
            betas=(self.beta1, 0.999),
        )
        return [opt_g, opt_d], []
