"""Lightning module for MNIST digit classification (excluding digit 5)."""

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """Simple CNN for MNIST digit classification."""

    def __init__(self, num_classes: int = 9) -> None:
        """
        Initialize Simple CNN.

        Args:
            num_classes: Number of output classes (9 for MNIST without digit 5)
        """
        super().__init__()

        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)

        # Pooling
        self.pool = nn.MaxPool2d(2, 2)

        # Fully connected layers
        # After 2 pooling layers: 28x28 -> 14x14 -> 7x7
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

        # Dropout for regularization
        self.dropout = nn.Dropout(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input images [B, 1, 28, 28]

        Returns:
            Logits [B, num_classes]
        """
        # Conv block 1
        x = F.relu(self.conv1(x))
        x = self.pool(x)  # 28x28 -> 14x14

        # Conv block 2
        x = F.relu(self.conv2(x))
        x = self.pool(x)  # 14x14 -> 7x7

        # Conv block 3
        x = F.relu(self.conv3(x))

        # Flatten
        x = x.view(-1, 64 * 7 * 7)

        # FC layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


class ClassifierModule(L.LightningModule):
    """
    Lightning module for MNIST digit classification.

    Trained on MNIST dataset excluding digit 5.
    Can be used to evaluate quality of generated samples.
    """

    def __init__(
        self,
        num_classes: int = 9,
        learning_rate: float = 1e-3,
    ) -> None:
        """
        Initialize Classifier module.

        Args:
            num_classes: Number of classes (9 for MNIST without digit 5)
            learning_rate: Learning rate for optimizer
        """
        super().__init__()
        self.save_hyperparameters()

        # Model
        self.model = SimpleCNN(num_classes=num_classes)

        # Hyperparameters
        self.learning_rate = learning_rate
        self.num_classes = num_classes

        # Loss function
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input images [B, 1, 28, 28]

        Returns:
            Logits [B, num_classes]
        """
        return self.model(x)

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """
        Training step.

        Args:
            batch: Tuple of (images, labels)
            batch_idx: Batch index

        Returns:
            Loss
        """
        images, labels = batch

        # Forward pass
        logits = self(images)

        # Compute loss
        loss = self.criterion(logits, labels)

        # Compute accuracy
        preds = torch.argmax(logits, dim=1)
        acc = (preds == labels).float().mean()

        # Log metrics
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_acc", acc, prog_bar=True)

        return loss

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """
        Validation step.

        Args:
            batch: Tuple of (images, labels)
            batch_idx: Batch index

        Returns:
            Loss
        """
        images, labels = batch

        # Forward pass
        logits = self(images)

        # Compute loss
        loss = self.criterion(logits, labels)

        # Compute accuracy
        preds = torch.argmax(logits, dim=1)
        acc = (preds == labels).float().mean()

        # Log metrics
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True)

        return loss

    def test_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """
        Test step.

        Args:
            batch: Tuple of (images, labels)
            batch_idx: Batch index

        Returns:
            Loss
        """
        images, labels = batch

        # Forward pass
        logits = self(images)

        # Compute loss
        loss = self.criterion(logits, labels)

        # Compute accuracy
        preds = torch.argmax(logits, dim=1)
        acc = (preds == labels).float().mean()

        # Log metrics
        self.log("test_loss", loss)
        self.log("test_acc", acc)

        return loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """
        Configure optimizer.

        Returns:
            Adam optimizer
        """
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
        )
        return optimizer

    def predict_step(
        self, batch: torch.Tensor | tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Prediction step.

        Args:
            batch: Input images or tuple of (images, labels)
            batch_idx: Batch index

        Returns:
            Tuple of (predicted_classes, probabilities)
        """
        # Handle both formats
        if isinstance(batch, tuple):
            images = batch[0]
        else:
            images = batch

        # Forward pass
        logits = self(images)

        # Get predictions and probabilities
        probs = F.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)

        return preds, probs
