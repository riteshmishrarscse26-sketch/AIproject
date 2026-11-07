"""General audio processing utilities for feature transformation and acoustic analysis.
"""

from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F


def compute_spectral_centroid(mel_spec: torch.Tensor) -> torch.Tensor:
    """Computes spectral centroid along the frequency axis over time.

    Args:
        mel_spec: (B, 1, F, T) or (F, T)

    Returns:
        centroid: (B, T) or (T,)
    """
    is_2d = mel_spec.dim() == 2
    if is_2d:
        mel_spec = mel_spec.unsqueeze(0).unsqueeze(0)
    elif mel_spec.dim() == 3:
        mel_spec = mel_spec.unsqueeze(1)

    f_bins = mel_spec.size(2)
    freqs = torch.arange(f_bins, device=mel_spec.device, dtype=mel_spec.dtype).view(1, 1, f_bins, 1)

    weights = torch.abs(mel_spec)
    norm = weights.sum(dim=2) + 1e-8
    centroid = (weights * freqs).sum(dim=2) / norm  # (B, 1, T)

    centroid = centroid.squeeze(1)
    if is_2d:
        centroid = centroid.squeeze(0)
    return centroid


def compute_spectral_flux(mel_spec: torch.Tensor) -> torch.Tensor:
    """Computes spectral flux (rate of spectral change between successive frames).

    Args:
        mel_spec: (B, 1, F, T)

    Returns:
        flux: (B, T - 1)
    """
    diff = mel_spec[..., 1:] - mel_spec[..., :-1]
    flux = torch.sqrt(torch.sum(diff**2, dim=-2) + 1e-8)
    return flux.squeeze(1)
