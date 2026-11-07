"""TALL: Thumbnail Layout for Deepfake Video Detection (Baseline Model).

Implements the baseline comparison architecture from:
'TALL: Thumbnail Layout for Deepfake Video Detection' (ICCV 2023).
Transforms sequential video frames into a composite thumbnail layout,
capturing spatiotemporal correlations in a compact visual footprint.
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class TALLThumbnailLayout(nn.Module):
    """Rearranges consecutive video frames into a 2x2 or 4x4 thumbnail grid."""

    def __init__(self, grid_size: int = 2):
        super().__init__()
        self.grid_size = grid_size

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """Args:

            frames: (B, T, C, H, W) where T >= grid_size * grid_size.

        Returns:
            thumbnail: (B, C, H * grid_size, W * grid_size)
        """
        b, t, c, h, w = frames.shape
        k = self.grid_size
        num_needed = k * k
        if t < num_needed:
            # Repeat frames if fewer than needed
            repeats = (num_needed + t - 1) // t
            frames = frames.repeat(1, repeats, 1, 1, 1)[:, :num_needed]
        else:
            # Select uniform interval of frames
            indices = torch.linspace(0, t - 1, num_needed).long()
            frames = frames[:, indices]

        # Reshape into grid
        # frames: (B, k, k, C, H, W)
        frames_grid = frames.view(b, k, k, c, h, w)
        # Permute to (B, C, k, H, k, W)
        frames_perm = frames_grid.permute(0, 3, 1, 4, 2, 5)
        # Reshape to (B, C, k * H, k * W)
        thumbnail = frames_perm.contiguous().view(b, c, k * h, k * w)
        return thumbnail


class TALLDetector(nn.Module):
    """TALL Deepfake Detector with CNN backbone on thumbnail layout."""

    def __init__(
        self,
        in_channels: int = 3,
        grid_size: int = 2,
        base_channels: int = 32,
        num_classes: int = 1,
    ):
        super().__init__()
        self.layout = TALLThumbnailLayout(grid_size=grid_size)

        self.backbone = nn.Sequential(
            # Stage 1
            nn.Conv2d(in_channels, base_channels, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            # Stage 2
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            # Stage 3
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            # Stage 4
            nn.Conv2d(base_channels * 4, base_channels * 8, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Linear(base_channels * 8, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def extract_features(self, frames: torch.Tensor) -> torch.Tensor:
        """Extracts TALL feature embedding from video frames.

        Args:
            frames: (B, T, C, H, W)
        Returns:
            embedding: (B, base_channels * 8)
        """
        thumb = self.layout(frames)
        feat = self.backbone(thumb)
        return feat.flatten(1)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """Returns classification logits (B, 1)."""
        emb = self.extract_features(frames)
        return self.classifier(emb)
