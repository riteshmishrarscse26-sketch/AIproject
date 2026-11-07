"""Video utilities for frame extraction, normalization, and video preprocessing.
"""

from typing import List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn.functional as F


def sample_video_frames(
    frames: Union[np.ndarray, torch.Tensor],
    num_frames: int = 16,
) -> Union[np.ndarray, torch.Tensor]:
    """Uniformly samples num_frames from video sequence."""
    total = len(frames)
    if total == num_frames:
        return frames
    elif total < num_frames:
        indices = np.pad(np.arange(total), (0, num_frames - total), mode="edge")
    else:
        indices = np.linspace(0, total - 1, num_frames, dtype=int)
    return frames[indices]


def generate_synthetic_video_frames(
    num_frames: int = 16,
    height: int = 224,
    width: int = 224,
    channels: int = 3,
    is_fake: bool = False,
) -> torch.Tensor:
    """Generates synthetic video frame sequences for simulation and testing.

    Args:
        num_frames: Sequence length T
        height: Spatial height H
        width: Spatial width W
        channels: Color channels C
        is_fake: If True, introduces temporal flickering and spatial artifacts

    Returns:
        frames: (T, C, H, W) normalized tensor in [0, 1]
    """
    frames = []
    # Base moving object simulation
    x_c = np.linspace(width * 0.3, width * 0.7, num_frames)
    y_c = np.linspace(height * 0.3, height * 0.7, num_frames)

    y_grid, x_grid = np.ogrid[:height, :width]

    for t in range(num_frames):
        cx, cy = x_c[t], y_c[t]
        # Gaussian blob moving continuously
        radius = min(height, width) * 0.15
        mask = np.exp(-((x_grid - cx) ** 2 + (y_grid - cy) ** 2) / (2 * radius**2))

        frame = np.zeros((channels, height, width), dtype=np.float32)
        frame[0] = mask * 0.8
        frame[1] = mask * 0.5
        frame[2] = mask * 0.2

        if is_fake:
            # Physical discontinuity: high-frequency noise & irregular temporal flicker
            flicker = np.random.uniform(0.7, 1.3)
            noise = np.random.normal(0, 0.05, (channels, height, width)).astype(np.float32)
            frame = np.clip(frame * flicker + noise, 0.0, 1.0)

        frames.append(torch.from_numpy(frame))

    return torch.stack(frames)  # (T, C, H, W)
