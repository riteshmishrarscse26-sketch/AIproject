"""Baseline Feature Concatenation Fusion for Audio-Visual NSG Features.

Combines temporally aligned video NSG features and audio NSG features
via projection, normalization, and linear/MLP concatenation.
"""

from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConcatenationFusion(nn.Module):
    """Baseline Multimodal Feature Concatenation Module."""

    def __init__(
        self,
        video_dim: int = 256,
        audio_dim: int = 256,
        joint_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.video_proj = nn.Sequential(
            nn.Linear(video_dim, joint_dim // 2),
            nn.LayerNorm(joint_dim // 2),
            nn.ReLU(inplace=True),
        )
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, joint_dim // 2),
            nn.LayerNorm(joint_dim // 2),
            nn.ReLU(inplace=True),
        )

        self.joint_mlp = nn.Sequential(
            nn.Linear(joint_dim, joint_dim),
            nn.LayerNorm(joint_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(joint_dim, joint_dim),
        )

    def forward(
        self,
        video_features: torch.Tensor,
        audio_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Args:

            video_features: (B, T, video_dim) or (B, video_dim)
            audio_features: (B, T, audio_dim) or (B, audio_dim)

        Returns:
            fused_seq: (B, T, joint_dim) if sequential, else (B, joint_dim)
            fused_pooled: (B, joint_dim)
        """
        is_seq = video_features.dim() == 3

        v_proj = self.video_proj(video_features)
        a_proj = self.audio_proj(audio_features)

        # Concatenate along feature dimension
        concat_feat = torch.cat([v_proj, a_proj], dim=-1)
        fused = self.joint_mlp(concat_feat)

        if is_seq:
            fused_pooled = fused.mean(dim=1)
            return fused, fused_pooled
        else:
            return fused, fused
