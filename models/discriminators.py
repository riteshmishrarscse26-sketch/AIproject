"""Discriminator architectures for NSG feature representations.

Provides 1D temporal convolutional discriminators and multi-layer perceptron (MLP)
discriminators for visual, acoustic, and multimodal NSG features.
"""

from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalConvBlock(nn.Module):
    """1D Temporal Convolutional Block with Residual connection."""

    def __init__(self, channels: int, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, padding=kernel_size // 2
        )
        self.bn1 = nn.BatchNorm1d(channels)
        self.relu = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, padding=kernel_size // 2
        )
        self.bn2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        return self.relu(out + res)


class TemporalNSGDiscriminator(nn.Module):
    """Temporal Discriminator for sequence-level NSG features.

    Processes (B, T, D) temporal features using 1D temporal convolutions.
    """

    def __init__(
        self,
        in_dim: int = 256,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Conv1d(in_dim, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList(
            [TemporalConvBlock(hidden_dim, kernel_size=3, dropout=dropout) for _ in range(num_layers)]
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:

            x: (B, T, in_dim) or (B, in_dim)

        Returns:
            logits: (B, 1)
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (B, 1, in_dim)

        # Transpose to (B, channels, T) for Conv1d
        x = x.transpose(1, 2)
        feat = self.input_proj(x)
        for block in self.blocks:
            feat = block(feat)
        pooled = self.pool(feat).squeeze(-1)
        logits = self.classifier(pooled)
        return logits

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts pooled embedding representation prior to classifier layer."""
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = x.transpose(1, 2)
        feat = self.input_proj(x)
        for block in self.blocks:
            feat = block(feat)
        return self.pool(feat).squeeze(-1)


class MLPDiscriminator(nn.Module):
    """Multi-Layer Perceptron Discriminator for vector features."""

    def __init__(
        self,
        in_dim: int = 256,
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]

        layers = []
        prev_dim = in_dim
        for h_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, h_dim),
                    nn.BatchNorm1d(h_dim),
                    nn.LeakyReLU(0.2, inplace=True),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = h_dim

        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(prev_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:

            x: (B, in_dim)

        Returns:
            logits: (B, 1)
        """
        if x.dim() == 3:
            x = x.mean(dim=1)
        feat = self.backbone(x)
        logits = self.head(feat)
        return logits

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.mean(dim=1)
        return self.backbone(x)
