"""Audio Encoder for Audio NSG features.

Integrates audio score estimation, NSG-like dynamic extraction, and temporal
encoding to produce robust acoustic feature representations for deepfake detection.
"""

from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.audio.audio_score import AudioScoreEstimator
from models.audio.audio_nsg import AudioNSGExtractor


class TemporalAttentionPool(nn.Module):
    """Attention-weighted temporal pooling over sequence dimension."""

    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Args:

            x: (B, T, D)

        Returns:
            pooled: (B, D)
        """
        weights = self.attn(x)  # (B, T, 1)
        if mask is not None:
            weights = weights.masked_fill(~mask.unsqueeze(-1), -1e9)
        weights = F.softmax(weights, dim=1)
        pooled = (x * weights).sum(dim=1)
        return pooled


class AudioNSGEncoder(nn.Module):
    """End-to-End Audio NSG Encoder.

    Transforms raw log-Mel spectrograms S into aligned temporal Audio NSG features
    and pooled clip-level representations.
    """

    def __init__(
        self,
        base_channels: int = 32,
        num_frequency_bands: int = 8,
        feature_dim: int = 256,
        score_checkpoint: Optional[str] = None,
        default_timestep: int = 50,
        pooling_type: str = "mean",
    ):
        super().__init__()
        self.score_estimator = AudioScoreEstimator(
            base_channels=base_channels,
            checkpoint_path=score_checkpoint,
            default_timestep=default_timestep,
        )
        self.nsg_extractor = AudioNSGExtractor(
            num_frequency_bands=num_frequency_bands,
            out_feature_dim=feature_dim,
        )

        self.pooling_type = pooling_type
        if pooling_type == "attention":
            self.pooler = TemporalAttentionPool(feature_dim)
        else:
            self.pooler = None

        self.out_norm = nn.LayerNorm(feature_dim)

    def forward(
        self,
        mel_spec: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None,
        return_sequence: bool = True,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Args:

            mel_spec: (B, 1, F, T) or (B, F, T) log-Mel spectrogram
            timesteps: Optional diffusion timesteps (B,)
            return_sequence: Whether to return temporal sequence (B, T, D)

        Returns:
            If return_sequence is True:
                seq_features: (B, T, feature_dim)
                pooled_feature: (B, feature_dim)
            Else:
                pooled_feature: (B, feature_dim)
        """
        # 1. Estimate audio diffusion score field nabla_S log p(S)
        score_field = self.score_estimator(mel_spec, timesteps=timesteps)

        # 2. Extract Audio NSG spatiotemporal features
        seq_features, _ = self.nsg_extractor(score_field, mel_spec)
        seq_features = self.out_norm(seq_features)

        # 3. Pool across temporal dimension
        if self.pooling_type == "attention" and self.pooler is not None:
            pooled_feature = self.pooler(seq_features)
        elif self.pooling_type == "max":
            pooled_feature = seq_features.max(dim=1)[0]
        else:  # mean pooling
            pooled_feature = seq_features.mean(dim=1)

        if return_sequence:
            return seq_features, pooled_feature
        return pooled_feature
