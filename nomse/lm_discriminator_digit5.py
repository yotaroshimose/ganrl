"""Lightning module for training discriminator on digit 5 vs diffusion-generated non-5."""

import lightning as L
import torch
import torch.nn as nn

from nomse.binary_digit_classifier import BinaryDigitClassifier


class DiscriminatorDigit5Module(L.LightningModule):
    """
    Lightning module for training discriminator to distinguish digit 5 from non-5.

    Uses:
    - Real digit 5 images (labeled as class 1 = "real")
    - Pre-generated non-5 images from diffusion model (labeled as class 0 = "fake")

    The training data combines real 5s and pre-generated non-5s in a balanced way.
    """

    def __init__(
        self,
        discriminator: BinaryDigitClassifier | None = None,
        classifier_checkpoint: str | None = None,
        learning_rate: float = 1e-4,
        beta1: float = 0.5,
    ) -> None:
        """
        Initialize discriminator training module.

        Args:
            discriminator: Binary digit classifier (if None, loads from classifier_checkpoint)
            classifier_checkpoint: Path to pre-trained classifier checkpoint
            learning_rate: Learning rate for discriminator (only trains FC2 layer)
            beta1: Beta1 parameter for Adam optimizer
        """
        super().__init__()
        self.save_hyperparameters(ignore=["discriminator"])

        print("=" * 60)
        print("Initializing Discriminator Training Module")
        print("=" * 60)

        # Create or use provided discriminator
        if discriminator is None:
            if classifier_checkpoint is None:
                raise ValueError(
                    "Must provide either discriminator or classifier_checkpoint"
                )
            print(f"\n1. Loading discriminator from classifier checkpoint...")
            print(f"   Checkpoint: {classifier_checkpoint}")
            self.discriminator = BinaryDigitClassifier.from_classifier_checkpoint(
                classifier_checkpoint
            )
            print("   ✓ Discriminator loaded")
        else:
            self.discriminator = discriminator
            print("\n1. Using provided discriminator")

        # Hyperparameters
        self.classifier_checkpoint = classifier_checkpoint
        self.learning_rate = learning_rate
        self.beta1 = beta1

        # Loss function (for binary classification)
        self.criterion = nn.CrossEntropyLoss()

        print("\n" + "=" * 60)
        print("Discriminator Training Module Initialized Successfully")
        print("=" * 60)
        print("\nConfiguration:")
        print(f"  Learning rate: {learning_rate}")
        print(f"  Beta1: {beta1}")
        print("\nModel Status:")
        print("  Discriminator: TRAINABLE (FC2 layer only) 🔥")
        print("  CNN backbone: FROZEN ❄️")
        print("=" * 60 + "\n")

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """
        Training step for discriminator.

        The batch contains alternating samples of:
        - Real digit 5 images (label = 1)
        - Pre-generated non-5 images (label = 0)

        Args:
            batch: Tuple of (images, labels)
            batch_idx: Batch index

        Returns:
            Loss tensor
        """
        images, labels = batch

        # Forward pass
        logits = self.discriminator(images)

        # Compute loss
        loss = self.criterion(logits, labels)

        # Compute accuracy
        with torch.no_grad():
            preds = torch.argmax(logits, dim=1)
            acc = (preds == labels).float().mean()

            # Separate accuracy for real (label=1) and fake (label=0)
            real_mask = labels == 1
            fake_mask = labels == 0

            if real_mask.any():
                acc_real = (preds[real_mask] == 1).float().mean()
            else:
                acc_real = torch.tensor(0.0, device=self.device)

            if fake_mask.any():
                acc_fake = (preds[fake_mask] == 0).float().mean()
            else:
                acc_fake = torch.tensor(0.0, device=self.device)

        # Log metrics
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_acc", acc, prog_bar=True)
        self.log("train_acc_real", acc_real, prog_bar=False)
        self.log("train_acc_fake", acc_fake, prog_bar=False)

        return loss

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> None:
        """
        Validation step - evaluate discriminator on combined dataset.

        Args:
            batch: Tuple of (images, labels)
            batch_idx: Batch index
        """
        images, labels = batch

        # Forward pass
        logits = self.discriminator(images)

        # Compute loss
        loss = self.criterion(logits, labels)

        # Compute accuracy
        preds = torch.argmax(logits, dim=1)
        acc = (preds == labels).float().mean()

        # Separate accuracy for real (label=1) and fake (label=0)
        real_mask = labels == 1
        fake_mask = labels == 0

        if real_mask.any():
            acc_real = (preds[real_mask] == 1).float().mean()
            # Compute probability of "real" for digit 5
            real_probs = torch.softmax(logits[real_mask], dim=1)
            digit5_prob_real = real_probs[:, 1].mean()
        else:
            acc_real = torch.tensor(0.0, device=self.device)
            digit5_prob_real = torch.tensor(0.0, device=self.device)

        if fake_mask.any():
            acc_fake = (preds[fake_mask] == 0).float().mean()
            # Compute probability of "fake" for non-5
            fake_probs = torch.softmax(logits[fake_mask], dim=1)
            non5_prob_fake = fake_probs[:, 0].mean()
        else:
            acc_fake = torch.tensor(0.0, device=self.device)
            non5_prob_fake = torch.tensor(0.0, device=self.device)

        # Log metrics
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True)
        self.log("val_acc_real", acc_real, prog_bar=False)
        self.log("val_acc_fake", acc_fake, prog_bar=False)
        self.log("val_digit5_prob_real", digit5_prob_real, prog_bar=False)
        self.log("val_non5_prob_fake", non5_prob_fake, prog_bar=False)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """
        Configure optimizer for discriminator.

        Only trains the FC2 layer (binary classification head).
        CNN backbone remains frozen.

        Returns:
            Adam optimizer
        """
        optimizer = torch.optim.Adam(
            self.discriminator.get_trainable_parameters(),  # Only FC2 layer
            lr=self.learning_rate,
            betas=(self.beta1, 0.999),
        )
        return optimizer
