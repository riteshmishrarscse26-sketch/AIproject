"""Feature normalization utilities for visual, audio, and multimodal representations.
"""

from typing import Optional, Union
import torch
import torch.nn.functional as F


def l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    """L2 normalizes tensor along specified dimension."""
    return F.normalize(x, p=2, dim=dim, eps=eps)


def standardize(
    x: torch.Tensor, dim: int = -1, eps: float = 1e-6
) -> torch.Tensor:
    """Centers to zero mean and scales to unit variance along specified dimension."""
    mean = x.mean(dim=dim, keepdim=True)
    std = x.std(dim=dim, keepdim=True, unbiased=False) + eps
    return (x - mean) / std


def min_max_normalize(
    x: torch.Tensor, dim: int = -1, eps: float = 1e-6
) -> torch.Tensor:
    """Scales tensor values to [0, 1] range."""
    min_val = x.amin(dim=dim, keepdim=True)
    max_val = x.amax(dim=dim, keepdim=True)
    return (x - min_val) / (max_val - min_val + eps)
