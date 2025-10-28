"""Binary digit classifier adapted from pre-trained 9-class classifier."""

import torch
import torch.nn as nn

from nomse.lm_classifier import ClassifierModule, SimpleCNN


class BinaryDigitClassifier(nn.Module):
    """
    Binary classifier for real vs fake digit 5.

    Adapted from pre-trained 9-class MNIST classifier.
    Freezes CNN backbone and only trains new binary classification head.
    """

    def __init__(self, pretrained_cnn: SimpleCNN) -> None:
        """
        Initialize binary digit classifier.

        Args:
            pretrained_cnn: Pre-trained SimpleCNN model
        """
        super().__init__()

        # Extract CNN backbone from pre-trained model
        self.conv1 = pretrained_cnn.conv1
        self.conv2 = pretrained_cnn.conv2
        self.conv3 = pretrained_cnn.conv3
        self.pool = pretrained_cnn.pool
        self.fc1 = pretrained_cnn.fc1
        self.dropout = pretrained_cnn.dropout

        # Freeze all pre-trained layers
        for param in self.conv1.parameters():
            param.requires_grad = False
        for param in self.conv2.parameters():
            param.requires_grad = False
        for param in self.conv3.parameters():
            param.requires_grad = False
        for param in self.fc1.parameters():
            param.requires_grad = False

        # New binary classification head (trainable)
        self.fc2 = nn.Linear(128, 2)  # 2 classes: fake (0) vs real (1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input images [B, 1, 28, 28]

        Returns:
            Binary logits [B, 2] - [fake_logit, real_logit]
        """
        # Frozen CNN backbone
        x = torch.nn.functional.relu(self.conv1(x))
        x = self.pool(x)

        x = torch.nn.functional.relu(self.conv2(x))
        x = self.pool(x)

        x = torch.nn.functional.relu(self.conv3(x))

        # Flatten
        x = x.view(-1, 64 * 7 * 7)

        # Frozen FC1
        x = torch.nn.functional.relu(self.fc1(x))
        x = self.dropout(x)

        # New trainable FC2 (binary classification)
        x = self.fc2(x)

        return x

    @classmethod
    def load_from_pretrained_checkpoint(
        cls, checkpoint_path: str
    ) -> "BinaryDigitClassifier":
        """
        Load binary classifier from pre-trained 9-class classifier checkpoint.

        Args:
            checkpoint_path: Path to pre-trained ClassifierModule checkpoint

        Returns:
            BinaryDigitClassifier with frozen CNN backbone
        """
        print(f"Loading pre-trained classifier from: {checkpoint_path}")

        # Load pre-trained 9-class classifier
        pretrained_module = ClassifierModule.load_from_checkpoint(checkpoint_path)

        # Extract SimpleCNN model
        pretrained_cnn = pretrained_module.model

        # Create binary classifier
        binary_classifier = cls(pretrained_cnn)

        print("Binary digit classifier created:")
        print("  - CNN backbone: FROZEN (pre-trained)")
        print("  - FC1 layer: FROZEN (pre-trained)")
        print("  - FC2 layer: TRAINABLE (new binary head)")

        return binary_classifier

    def get_trainable_parameters(self):
        """
        Get only the trainable parameters (new FC2 layer).

        Returns:
            Iterator of trainable parameters
        """
        return self.fc2.parameters()

    def freeze(self) -> None:
        """Freeze all parameters (makes model non-trainable)."""
        for param in self.parameters():
            param.requires_grad = False

    def unfreeze(self) -> None:
        """Unfreeze all parameters (makes model trainable)."""
        for param in self.parameters():
            param.requires_grad = True

    def freeze_all(self) -> None:
        """Freeze all parameters including the new FC2 layer."""
        self.freeze()

    def unfreeze_fc2(self) -> None:
        """Unfreeze only the new FC2 layer."""
        for param in self.fc2.parameters():
            param.requires_grad = True
