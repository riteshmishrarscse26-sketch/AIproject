"""Joint Multimodal Deep MMD Detector.

Combines the physics-inspired Video NSG and Audio NSG representations
via joint multimodal fusion (concatenation or cross-attention) and
detects AI-generated content using Deep Maximum Mean Discrepancy (dMMD).
"""

from typing import Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.deep_mmd import DeepMMD
from models.multimodal.joint_representation import JointMultimodalRepresentation


class JointMultimodalMMDDetector(nn.Module):
    """Full End-to-End Multimodal Deepfake Detector with Deep MMD."""

    def __init__(
        self,
        video_dim: int = 256,
        audio_dim: int = 256,
        joint_dim: int = 256,
        projection_dim: int = 64,
        fusion_type: str = "cross_attention",
        num_heads: int = 4,
        num_layers: int = 2,
        sigmas: Optional[List[float]] = None,
        lambda_reg: float = 0.01,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.joint_rep = JointMultimodalRepresentation(
            video_dim=video_dim,
            audio_dim=audio_dim,
            joint_dim=joint_dim,
            fusion_type=fusion_type,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
        )

        self.deep_mmd = DeepMMD(
            in_dim=joint_dim,
            hidden_dim=joint_dim // 2,
            out_dim=projection_dim,
            sigmas=sigmas,
            lambda_reg=lambda_reg,
            dropout=dropout,
        )

        # Auxiliary linear classifier for hybrid training / evaluation
        self.aux_classifier = nn.Linear(joint_dim, 1)

    def extract_joint_features(
        self,
        video_features: torch.Tensor,
        audio_features: torch.Tensor,
    ) -> torch.Tensor:
        """Extracts fused multimodal representation vector."""
        return self.joint_rep(video_features, audio_features)

    def forward(
        self,
        real_video: torch.Tensor,
        real_audio: torch.Tensor,
        fake_video: Optional[torch.Tensor] = None,
        fake_audio: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Computes MMD loss and auxiliary classification loss.

        Args:
            real_video: (B_real, T, D_v)
            real_audio: (B_real, T, D_a)
            fake_video: (B_fake, T, D_v) (optional)
            fake_audio: (B_fake, T, D_a) (optional)

        Returns:
            mmd_loss: Deep MMD loss
            mmd_val: Discrepancy between real and fake
            aux_loss: Auxiliary cross-entropy / BCE loss
        """
        real_joint = self.joint_rep(real_video, real_audio)

        if fake_video is not None and fake_audio is not None:
            fake_joint = self.joint_rep(fake_video, fake_audio)
            mmd_loss, mmd_val = self.deep_mmd(real_joint, fake_joint)

            # Auxiliary BCE loss
            logits_real = self.aux_classifier(real_joint)
            logits_fake = self.aux_classifier(fake_joint)
            loss_real = F.binary_cross_entropy_with_logits(logits_real, torch.zeros_like(logits_real))
            loss_fake = F.binary_cross_entropy_with_logits(logits_fake, torch.ones_like(logits_fake))
            aux_loss = (loss_real + loss_fake) / 2.0
            total_loss = mmd_loss + 0.1 * aux_loss
            return total_loss, mmd_val, aux_loss
        else:
            mmd_loss, mmd_val = self.deep_mmd(real_joint, None)
            return mmd_loss, mmd_val, None

    def update_real_bank(
        self, video_features: torch.Tensor, audio_features: torch.Tensor, max_size: int = 500
    ):
        """Updates internal reference bank of real multimodal samples."""
        with torch.no_grad():
            joint_feats = self.joint_rep(video_features, audio_features)
            self.deep_mmd.update_real_bank(joint_feats, max_size=max_size)

    def score_sample(
        self, video_features: torch.Tensor, audio_features: torch.Tensor
    ) -> torch.Tensor:
        """Computes MMD discrepancy detection score against real reference bank."""
        joint_feats = self.joint_rep(video_features, audio_features)
        return self.deep_mmd.score_sample(joint_feats)

    def predict(
        self,
        video_features: torch.Tensor,
        audio_features: torch.Tensor,
        threshold: Optional[float] = None,
    ) -> torch.Tensor:
        """Binary prediction: 0 for Real, 1 for Fake."""
        joint_feats = self.joint_rep(video_features, audio_features)
        return self.deep_mmd.predict(joint_feats, threshold=threshold)
