"""Audio utilities for audio manipulation, synthetic sample generation, and verification.
"""

import math
from typing import Optional, Tuple
import numpy as np
import soundfile as sf
import torch


def generate_synthetic_audio(
    duration_sec: float = 4.0,
    sample_rate: int = 16000,
    is_fake: bool = False,
    pitch_hz: float = 160.0,
) -> torch.Tensor:
    """Generates synthetic audio waveform simulating natural or generative speech.

    Args:
        duration_sec: Audio duration in seconds
        sample_rate: Audio sampling rate (e.g. 16000)
        is_fake: If True, injects synthetic vocoder phase noise and harmonic jitter
        pitch_hz: Fundamental frequency (F0)

    Returns:
        waveform: Tensor of shape (1, num_samples)
    """
    num_samples = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False)

    # Harmonic acoustic synthesis (F0, F1, F2 formant simulation)
    harmonics = [1.0, 2.0, 3.0, 4.0, 5.0]
    weights = [0.8, 0.4, 0.25, 0.15, 0.1]

    signal = np.zeros(num_samples)
    for h, w in zip(harmonics, weights):
        freq = pitch_hz * h
        # Amplitude modulation simulating natural speech cadence (syllables ~ 4 Hz)
        amp_mod = 0.5 * (1.0 + np.sin(2 * np.pi * 3.5 * t))
        if is_fake:
            # Synthetic generative speech artifacts: phase randomization & jitter
            jitter = np.random.normal(0, 0.05, num_samples)
            signal += w * amp_mod * np.sin(2 * np.pi * freq * t + jitter)
        else:
            signal += w * amp_mod * np.sin(2 * np.pi * freq * t)

    if is_fake:
        # Vocoder high-frequency buzz artifact
        buzz = 0.03 * np.random.normal(0, 1.0, num_samples)
        signal += buzz

    # Normalize amplitude
    signal = signal / (np.max(np.abs(signal)) + 1e-8) * 0.9
    return torch.from_numpy(signal).float().unsqueeze(0)


def save_audio(
    waveform: torch.Tensor,
    save_path: str,
    sample_rate: int = 16000,
):
    """Saves torch audio waveform to disk via soundfile."""
    if waveform.dim() == 2:
        waveform = waveform.squeeze(0)
    data = waveform.cpu().numpy()
    sf.write(save_path, data, sample_rate)
