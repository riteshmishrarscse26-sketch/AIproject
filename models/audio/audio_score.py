"""Audio Diffusion Score Estimator for Time-Frequency Spectrograms.

Estimates the score function (probability density gradient)
    s_theta(S) approx nabla_S log p(S)
from 2D time-frequency log-Mel spectrogram representations of audio.
Physics inspiration: Real acoustic speech features adhere to vocal tract dynamics
and continuous acoustic resonance manifolds. Deviations in the learned score
vector field reveal synthetic vocoder and generative model artifacts.
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional embedding for diffusion timestep t."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Args:

            timesteps: 1D Tensor of diffusion steps (B,)
        """
        device = timesteps.device
        half_dim = self.dim // 2
        emb_scale = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device, dtype=torch.float32) * -emb_scale)
        emb = timesteps.float()[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class AudioScoreResBlock(nn.Module):
    """Residual block conditioned on diffusion timestep embedding for 2D spectrograms."""

    def __init__(self, in_channels: int, out_channels: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        self.time_proj = nn.Linear(time_dim, out_channels)

        self.norm2 = nn.GroupNorm(8, out_channels)
        self.act2 = nn.SiLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_conv = nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act1(self.norm1(x)))
        t_proj = self.time_proj(t_emb)[:, :, None, None]
        h = h + t_proj
        h = self.conv2(self.act2(self.norm2(h)))
        return h + self.residual_conv(x)


class AudioScoreUNet(nn.Module):
    """U-Net architecture for estimating score gradient nabla_S log p(S)

    over log-Mel spectrogram representation S of shape (B, 1, F, T).
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        time_dim: int = 128,
    ):
        super().__init__()
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # Encoder
        self.in_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.enc1 = AudioScoreResBlock(base_channels, base_channels, time_dim)
        self.down1 = nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1)

        self.enc2 = AudioScoreResBlock(base_channels * 2, base_channels * 2, time_dim)
        self.down2 = nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1)

        # Bottleneck
        self.mid1 = AudioScoreResBlock(base_channels * 4, base_channels * 4, time_dim)
        self.mid2 = AudioScoreResBlock(base_channels * 4, base_channels * 4, time_dim)

        # Decoder
        self.up2 = nn.ConvTranspose2d(
            base_channels * 4, base_channels * 2, kernel_size=4, stride=2, padding=1
        )
        self.dec2 = AudioScoreResBlock(base_channels * 4, base_channels * 2, time_dim)

        self.up1 = nn.ConvTranspose2d(
            base_channels * 2, base_channels, kernel_size=4, stride=2, padding=1
        )
        self.dec1 = AudioScoreResBlock(base_channels * 2, base_channels, time_dim)

        self.out_norm = nn.GroupNorm(8, base_channels)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, mel_spec: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """Args:

            mel_spec: (B, 1, F, T)
            timesteps: (B,) diffusion timesteps

        Returns:
            score: (B, 1, F, T) estimated score field nabla_S log p(S)
        """
        orig_h, orig_w = mel_spec.shape[-2:]
        t_emb = self.time_embed(timesteps)

        x0 = self.in_conv(mel_spec)
        x1 = self.enc1(x0, t_emb)
        d1 = self.down1(x1)

        x2 = self.enc2(d1, t_emb)
        d2 = self.down2(x2)

        m = self.mid1(d2, t_emb)
        m = self.mid2(m, t_emb)

        u2 = self.up2(m)
        # Pad/crop if shape differs due to odd dimensions
        if u2.shape[-2:] != x2.shape[-2:]:
            u2 = F.interpolate(u2, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = torch.cat([u2, x2], dim=1)
        dec2 = self.dec2(u2, t_emb)

        u1 = self.up1(dec2)
        if u1.shape[-2:] != x1.shape[-2:]:
            u1 = F.interpolate(u1, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = torch.cat([u1, x1], dim=1)
        dec1 = self.dec1(u1, t_emb)

        out = self.out_conv(self.out_act(self.out_norm(dec1)))
        if out.shape[-2:] != (orig_h, orig_w):
            out = F.interpolate(out, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        return out


class AudioScoreEstimator(nn.Module):
    """Wrapper that estimates score function nabla_S log p(S) on audio spectrograms,

    supporting pretrained diffusion weights or analytically derived score estimators.
    """

    def __init__(
        self,
        base_channels: int = 32,
        checkpoint_path: Optional[str] = None,
        default_timestep: int = 50,
    ):
        super().__init__()
        self.unet = AudioScoreUNet(base_channels=base_channels)
        self.default_timestep = default_timestep

        if checkpoint_path is not None:
            self.load_checkpoint(checkpoint_path)

    def load_checkpoint(self, path: str):
        try:
            state_dict = torch.load(path, map_location="cpu")
            if "model" in state_dict:
                state_dict = state_dict["model"]
            self.unet.load_state_dict(state_dict, strict=False)
            print(f"[AudioScoreEstimator] Loaded checkpoint from {path}")
        except Exception as e:
            print(f"[AudioScoreEstimator] Warning: Could not load {path} ({e}). Using initialized weights.")

    def forward(
        self,
        mel_spec: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Args:

            mel_spec: (B, 1, F, T) or (B, F, T)
            timesteps: (B,) optional diffusion timestep

        Returns:
            score: (B, 1, F, T)
        """
        if mel_spec.dim() == 3:
            mel_spec = mel_spec.unsqueeze(1)

        b = mel_spec.size(0)
        if timesteps is None:
            timesteps = torch.full((b,), self.default_timestep, device=mel_spec.device, dtype=torch.long)

        score = self.unet(mel_spec, timesteps)
        return score
