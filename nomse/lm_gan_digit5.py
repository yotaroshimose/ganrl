"""Lightning module for GAN training digit 5 with binary classifier discriminator."""

import lightning as L
import torch
import torch.nn as nn

from nomse.binary_digit_classifier import BinaryDigitClassifier
from shared.generators import DCGANGenerator


class GANDigit5Module(L.LightningModule):
    """
    Lightning module for GAN training to generate digit 5.

    Uses adapted pre-trained classifier as discriminator (real vs fake digit 5).
    """

    def __init__(
        self,
        generator: DCGANGenerator | None = None,
        discriminator: BinaryDigitClassifier | None = None,
        latent_dim: int = 100,
        base_channels: int = 64,
        classifier_checkpoint: str | None = None,
        learning_rate_g: float = 2e-4,
        learning_rate_d: float = 1e-4,
        beta1: float = 0.5,
        d_update_frequency: int = 1,
    ) -> None:
        """
        Initialize GAN module for digit 5.

        Args:
            generator: DCGAN generator model (if None, creates new one)
            discriminator: Binary digit classifier (if None, loads from classifier_checkpoint)
            latent_dim: Dimension of noise vector
            base_channels: Base channels for generator
            classifier_checkpoint: Path to pre-trained classifier checkpoint
            learning_rate_g: Learning rate for generator
            learning_rate_d: Learning rate for discriminator (only trains new FC layer)
            beta1: Beta1 parameter for Adam optimizer
            d_update_frequency: Update discriminator once every N steps
        """
        super().__init__()
        self.save_hyperparameters(ignore=["generator", "discriminator"])

        # Create or use provided generator
        if generator is None:
            self.generator = DCGANGenerator(
                latent_dim=latent_dim,
                base_channels=base_channels,
            )
        else:
            self.generator = generator

        # Create or use provided discriminator
        if discriminator is None:
            if classifier_checkpoint is None:
                raise ValueError(
                    "Must provide either discriminator or classifier_checkpoint"
                )
            self.discriminator = BinaryDigitClassifier.from_classifier_checkpoint(
                classifier_checkpoint
            )
        else:
            self.discriminator = discriminator

        # Hyperparameters
        self.latent_dim = latent_dim
        self.base_channels = base_channels
        self.classifier_checkpoint = classifier_checkpoint
        self.learning_rate_g = learning_rate_g
        self.learning_rate_d = learning_rate_d
        self.beta1 = beta1
        self.d_update_frequency = d_update_frequency

        # Loss function (for binary classification)
        self.criterion = nn.CrossEntropyLoss()

        # Disable automatic optimization for GAN training
        self.automatic_optimization = False

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through generator.

        Args:
            z: Noise tensor of shape (batch_size, latent_dim, 1, 1)

        Returns:
            Generated images (digit 5)
        """
        return self.generator(z)

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> None:
        """
        Training step with adversarial training.

        Key differences from standard GAN:
        - Discriminator outputs [B, 2] logits for binary classification
        - Real images are labeled as class 1 (real)
        - Fake images are labeled as class 0 (fake)

        Args:
            batch: Tuple of (images, labels)
            batch_idx: Batch index
        """
        real_images, labels = batch
        batch_size = real_images.size(0)

        opt_g, opt_d = self.optimizers()  # type: ignore

        # ---------------------
        # Train Discriminator (Binary Classifier)
        # ---------------------
        update_discriminator = batch_idx % self.d_update_frequency == 0

        if update_discriminator:
            opt_d.zero_grad()

            # Real images - label as class 1 (real)
            real_logits = self.discriminator(real_images)
            real_labels = torch.ones(batch_size, dtype=torch.long, device=self.device)
            d_loss_real = self.criterion(real_logits, real_labels)

            # Fake images - label as class 0 (fake)
            noise = torch.randn(batch_size, self.latent_dim, 1, 1, device=self.device)
            fake_images = self.generator(noise)
            fake_logits = self.discriminator(fake_images.detach())
            fake_labels = torch.zeros(batch_size, dtype=torch.long, device=self.device)
            d_loss_fake = self.criterion(fake_logits, fake_labels)

            # Total discriminator loss
            d_loss = (d_loss_real + d_loss_fake) / 2
            self.manual_backward(d_loss)
            opt_d.step()
        else:
            # Compute discriminator outputs for metrics but don't update
            with torch.no_grad():
                real_logits = self.discriminator(real_images)
                noise = torch.randn(
                    batch_size, self.latent_dim, 1, 1, device=self.device
                )
                fake_images = self.generator(noise)
                fake_logits = self.discriminator(fake_images.detach())

                real_labels = torch.ones(
                    batch_size, dtype=torch.long, device=self.device
                )
                fake_labels = torch.zeros(
                    batch_size, dtype=torch.long, device=self.device
                )
                d_loss_real = self.criterion(real_logits, real_labels)
                d_loss_fake = self.criterion(fake_logits, fake_labels)
                d_loss = (d_loss_real + d_loss_fake) / 2

        # ---------------------
        # Train Generator
        # ---------------------
        opt_g.zero_grad()

        # Generate new noise for generator training
        noise = torch.randn(batch_size, self.latent_dim, 1, 1, device=self.device)
        fake_images = self.generator(noise)

        # Adversarial loss: fool the discriminator
        # Generator wants discriminator to classify fake images as real (class 1)
        gen_logits = self.discriminator(fake_images)
        gen_labels = torch.ones(batch_size, dtype=torch.long, device=self.device)
        g_loss = self.criterion(gen_logits, gen_labels)

        self.manual_backward(g_loss)
        opt_g.step()

        # Compute metrics
        with torch.no_grad():
            # Discriminator accuracy on real images (should predict class 1)
            real_preds = torch.argmax(real_logits, dim=1)
            d_acc_real = (real_preds == 1).float().mean()

            # Discriminator accuracy on fake images (should predict class 0)
            fake_preds = torch.argmax(fake_logits, dim=1)
            d_acc_fake = (fake_preds == 0).float().mean()

            # Overall discriminator accuracy
            d_acc = (d_acc_real + d_acc_fake) / 2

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
        Validation step - evaluate discriminator on real digit 5 and generated images.

        Args:
            batch: Tuple of (images, labels)
            batch_idx: Batch index
        """
        real_images, labels = batch
        batch_size = real_images.size(0)

        # Evaluate discriminator on real images (should predict class 1)
        real_logits = self.discriminator(real_images)
        real_labels = torch.ones(batch_size, dtype=torch.long, device=self.device)
        d_loss_real = self.criterion(real_logits, real_labels)

        # Generate fake images
        noise = torch.randn(batch_size, self.latent_dim, 1, 1, device=self.device)
        fake_images = self.generator(noise)
        fake_logits = self.discriminator(fake_images)
        fake_labels = torch.zeros(batch_size, dtype=torch.long, device=self.device)
        d_loss_fake = self.criterion(fake_logits, fake_labels)

        # Discriminator loss
        d_loss = (d_loss_real + d_loss_fake) / 2

        # Generator loss (adversarial only)
        gen_logits = self.discriminator(fake_images)
        gen_labels = torch.ones(batch_size, dtype=torch.long, device=self.device)
        g_loss = self.criterion(gen_logits, gen_labels)

        # Compute metrics
        real_preds = torch.argmax(real_logits, dim=1)
        d_acc_real = (real_preds == 1).float().mean()

        fake_preds = torch.argmax(fake_logits, dim=1)
        d_acc_fake = (fake_preds == 0).float().mean()

        d_acc = (d_acc_real + d_acc_fake) / 2

        # Compute probability of "real" for digit 5
        real_probs = torch.softmax(real_logits, dim=1)
        digit5_prob_real = real_probs[:, 1].mean()  # Probability of class 1 (real)

        # Log metrics
        self.log("val_g_loss", g_loss, prog_bar=True)
        self.log("val_d_loss", d_loss, prog_bar=True)
        self.log("val_d_acc", d_acc, prog_bar=True)
        self.log("val_digit5_prob_real", digit5_prob_real, prog_bar=False)

    def configure_optimizers(self) -> tuple[list[torch.optim.Optimizer], list]:
        """
        Configure optimizers for generator and discriminator.

        Discriminator only trains the new FC2 layer (binary head).
        Generator trains all parameters.

        Returns:
            Tuple of optimizer lists
        """
        opt_g = torch.optim.Adam(
            self.generator.parameters(),
            lr=self.learning_rate_g,
            betas=(self.beta1, 0.999),
        )
        opt_d = torch.optim.Adam(
            self.discriminator.get_trainable_parameters(),  # Only new FC2 layer
            lr=self.learning_rate_d,
            betas=(self.beta1, 0.999),
        )
        return [opt_g, opt_d], []
