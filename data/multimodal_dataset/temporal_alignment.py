"""Temporal Alignment Module for Multimodal Audio-Visual NSG Features.

Aligns disparate temporal resolutions between video (e.g. 16/25 fps) and
audio representations (e.g. 100 Hz Mel-spectrogram frames) onto a unified
temporal grid T_sync, enabling segment-level cross-modal interaction.
Supports artificial temporal shifts for desynchronization testing.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAlignment(nn.Module):
    """Aligns video and audio temporal sequences to a uniform length T_target."""

    def __init__(
        self,
        target_temporal_steps: int = 16,
        method: str = "adaptive_pool",
    ):
        super().__init__()
        self.target_steps = target_temporal_steps
        self.method = method.lower()

    def align_sequence(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        """Args:

            x: (B, T_in, D)

        Returns:
            aligned: (B, target_len, D)
        """
        if x.dim() == 2:
            # (B, D) vector -> expand to (B, target_len, D)
            return x.unsqueeze(1).repeat(1, target_len, 1)

        b, t_in, d = x.shape
        if t_in == target_len:
            return x

        # Transpose to (B, D, T_in) for 1D operations
        x_trans = x.transpose(1, 2)

        if self.method == "adaptive_pool":
            aligned = F.adaptive_avg_pool1d(x_trans, target_len)
        elif self.method == "linear_interp":
            aligned = F.interpolate(x_trans, size=target_len, mode="linear", align_corners=False)
        else:  # fallback to adaptive pool
            aligned = F.adaptive_avg_pool1d(x_trans, target_len)

        return aligned.transpose(1, 2).contiguous()

    def apply_desynchronization(
        self,
        audio_seq: torch.Tensor,
        shift_steps: int,
    ) -> torch.Tensor:
        """Shifts audio temporal frames relative to video to simulate A/V desynchronization.

        Args:
            audio_seq: (B, T, D)
            shift_steps: integer steps to shift (positive: audio lags, negative: audio leads)
        """
        if shift_steps == 0:
            return audio_seq

        b, t, d = audio_seq.shape
        shifted = torch.zeros_like(audio_seq)

        if shift_steps > 0:
            if shift_steps < t:
                shifted[:, shift_steps:, :] = audio_seq[:, : t - shift_steps, :]
        else:
            abs_s = abs(shift_steps)
            if abs_s < t:
                shifted[:, : t - abs_s, :] = audio_seq[:, abs_s:, :]

        return shifted

    def forward(
        self,
        video_seq: torch.Tensor,
        audio_seq: torch.Tensor,
        desync_shift_steps: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Aligns both modalities to self.target_steps.

        Args:
            video_seq: (B, T_v, D_v) or (B, D_v)
            audio_seq: (B, T_a, D_a) or (B, D_a)
            desync_shift_steps: Optional shift applied to audio

        Returns:
            aligned_video: (B, T_target, D_v)
            aligned_audio: (B, T_target, D_a)
        """
        v_aligned = self.align_sequence(video_seq, self.target_steps)
        a_aligned = self.align_sequence(audio_seq, self.target_steps)

        if desync_shift_steps != 0:
            a_aligned = self.apply_desynchronization(a_aligned, desync_shift_steps)

        return v_aligned, a_aligned
