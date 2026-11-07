"""Joint Multimodal Representation Module for Video NSG and Audio NSG.

Provides a unified interface combining:
1. Video NSG feature processing
2. Audio NSG feature processing
3. Configurable Multimodal Fusion ('concat' or 'cross_attention')
4. Joint multimodal representation extraction for Deep MMD detection.
"""

from typing import Dict, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.multimodal.fusion import ConcatenationFusion
from models.multimodal.cross_attention import CrossModalAttentionFusion


class JointMultimodalRepresentation(nn.Module):
    """Joint Audio-Visual Representation Network.

    Transforms aligned visual and acoustic score features into a unified joint
    embedding space for deepfake detection.
    """

    def __init__(
        self,
        video_dim: int = 256,
        audio_dim: int = 256,
        joint_dim: int = 256,
        fusion_type: str = "cross_attention",
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_gated_fusion: bool = True,
    ):
        super().__init__()
        self.fusion_type = fusion_type.lower()
        self.joint_dim = joint_dim

        if self.fusion_type == "concat":
            self.fusion_module = ConcatenationFusion(
                video_dim=video_dim,
                audio_dim=audio_dim,
                joint_dim=joint_dim,
                dropout=dropout,
            )
        elif self.fusion_type == "cross_attention":
            self.fusion_module = CrossModalAttentionFusion(
                video_in_dim=video_dim,
                audio_in_dim=audio_dim,
                joint_dim=joint_dim,
                num_heads=num_heads,
                num_layers=num_layers,
                dropout=dropout,
                use_gated_fusion=use_gated_fusion,
            )
        else:
            raise ValueError(f"Unsupported fusion type: {fusion_type}. Choose 'concat' or 'cross_attention'.")

        self.post_norm = nn.LayerNorm(joint_dim)

    def forward(
        self,
        video_features: torch.Tensor,
        audio_features: torch.Tensor,
        return_sequence: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Args:

            video_features: Aligned video NSG features (B, T, D_v) or (B, D_v)
            audio_features: Aligned audio NSG features (B, T, D_a) or (B, D_a)
            return_sequence: Whether to return sequence features (B, T, D_joint)

        Returns:
            joint_pooled: (B, joint_dim)
            Optional joint_seq: (B, T, joint_dim)
        """
        if self.fusion_type == "concat":
            seq_fused, pooled_fused = self.fusion_module(video_features, audio_features)
        else:  # cross_attention
            seq_fused, pooled_fused, _ = self.fusion_module(video_features, audio_features)

        pooled_fused = self.post_norm(pooled_fused)

        if return_sequence:
            seq_fused = self.post_norm(seq_fused)
            return pooled_fused, seq_fused
        return pooled_fused
