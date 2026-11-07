"""Audio NSG (Neural Score Gradient) Feature Extraction.

Constructs an Audio NSG-like representation based on estimated score dynamics.
Formulation:
    In acoustics, natural vocal and ambient sounds preserve physical continuity
    along harmonic frequency paths (spectral axis f) over time (temporal axis t).
    Given the estimated score field s_a(f, t) = nabla_S log p(S(f, t)), we compute:
    1. Spectral Score Gradient: nabla_f s_a(f, t) (rate of change across frequency bands)
    2. Temporal Score Dynamics: partial_t s_a(f, t) (rate of change across time frames)
    3. Audio NSG Field:
           g_a(f, t) = |nabla_f s_a(f, t)| / (|partial_t s_a(f, t)| + epsilon)
    4. Multi-band Frequency Pooling across temporal segments to yield (B, T_a, D_a) features.
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class AudioNSGExtractor(nn.Module):
    """Computes Audio NSG-like features from audio log-Mel spectrograms and score fields."""

    def __init__(
        self,
        num_frequency_bands: int = 8,
        out_feature_dim: int = 256,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.num_bands = num_frequency_bands
        self.out_dim = out_feature_dim
        self.eps = eps

        # 1D Convolutional project for mapping frequency band statistics to out_feature_dim
        # Band stats per temporal step:
        # [mean_ratio, std_ratio, mean_nabla_f, mean_partial_t, divergence, magnitude] * num_bands
        raw_stat_dim = num_frequency_bands * 6
        self.temporal_proj = nn.Sequential(
            nn.Conv1d(raw_stat_dim, out_feature_dim // 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_feature_dim // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(out_feature_dim // 2, out_feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_feature_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def compute_gradients(
        self, score_field: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calculates discrete spectral (frequency) and temporal derivatives.

        Args:
            score_field: (B, 1, F, T)

        Returns:
            nabla_f: (B, 1, F, T)
            partial_t: (B, 1, F, T)
            nsg_ratio: (B, 1, F, T)
        """
        # Frequency derivative (central difference with edge padding)
        f_padded = F.pad(score_field, (0, 0, 1, 1), mode="replicate")
        nabla_f = (f_padded[:, :, 2:, :] - f_padded[:, :, :-2, :]) / 2.0

        # Temporal derivative (central difference with edge padding)
        t_padded = F.pad(score_field, (1, 1, 0, 0), mode="replicate")
        partial_t = (t_padded[:, :, :, 2:] - t_padded[:, :, :, :-2]) / 2.0

        # Normalized Spatiotemporal Gradient ratio
        nsg_ratio = torch.abs(nabla_f) / (torch.abs(partial_t) + self.eps)

        return nabla_f, partial_t, nsg_ratio

    def forward(
        self,
        score_field: torch.Tensor,
        mel_spec: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Args:

            score_field: (B, 1, F, T) or (B, F, T)
            mel_spec: (B, 1, F, T) optional spectrogram

        Returns:
            audio_nsg_features: (B, T, out_feature_dim)
            aux_dict: Dictionary of intermediate statistics
        """
        if score_field.dim() == 3:
            score_field = score_field.unsqueeze(1)

        b, c, f, t = score_field.shape

        nabla_f, partial_t, nsg_ratio = self.compute_gradients(score_field)
        divergence = nabla_f + partial_t
        magnitude = torch.sqrt(nabla_f**2 + partial_t**2 + self.eps)

        # Partition frequency axis into sub-bands
        band_size = f // self.num_bands
        band_features = []

        for band_idx in range(self.num_bands):
            start_f = band_idx * band_size
            end_f = (band_idx + 1) * band_size if band_idx < self.num_bands - 1 else f

            sub_ratio = nsg_ratio[:, 0, start_f:end_f, :]  # (B, F_sub, T)
            sub_nf = nabla_f[:, 0, start_f:end_f, :]
            sub_pt = partial_t[:, 0, start_f:end_f, :]
            sub_div = divergence[:, 0, start_f:end_f, :]
            sub_mag = magnitude[:, 0, start_f:end_f, :]

            # Mean and std across frequency within each band
            m_ratio = sub_ratio.mean(dim=1)  # (B, T)
            s_ratio = sub_ratio.std(dim=1, unbiased=False)  # (B, T)
            m_nf = torch.abs(sub_nf).mean(dim=1)  # (B, T)
            m_pt = torch.abs(sub_pt).mean(dim=1)  # (B, T)
            m_div = sub_div.mean(dim=1)  # (B, T)
            m_mag = sub_mag.mean(dim=1)  # (B, T)

            band_stat = torch.stack(
                [m_ratio, s_ratio, m_nf, m_pt, m_div, m_mag], dim=1
            )  # (B, 6, T)
            band_features.append(band_stat)

        # Concatenate across bands: (B, num_bands * 6, T)
        raw_temporal_stats = torch.cat(band_features, dim=1)

        # Project via 1D convolutions: (B, out_feature_dim, T)
        proj_features = self.temporal_proj(raw_temporal_stats)

        # Transpose to (B, T, out_feature_dim)
        audio_nsg_features = proj_features.transpose(1, 2).contiguous()

        aux_dict = {
            "nsg_ratio": nsg_ratio,
            "nabla_f": nabla_f,
            "partial_t": partial_t,
            "raw_stats": raw_temporal_stats,
        }

        return audio_nsg_features, aux_dict
