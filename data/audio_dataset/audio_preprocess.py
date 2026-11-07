"""Audio Preprocessing and Spectrogram Extraction Pipeline.

Converts raw audio waveforms into standardized 2D Log-Mel Spectrograms
for Audio Diffusion and Audio NSG feature extraction.
"""

import math
from typing import Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T


class AudioPreprocessor:
    """Preprocesses raw audio waveforms into normalized log-Mel spectrograms."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        n_fft: int = 1024,
        hop_length: int = 160,
        win_length: int = 1024,
        f_min: float = 0.0,
        f_max: float = 8000.0,
        target_length_sec: float = 4.0,
    ):
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.f_min = f_min
        self.f_max = f_max
        self.target_length_sec = target_length_sec
        self.target_samples = int(sample_rate * target_length_sec)
        self.target_frames = int(self.target_samples // hop_length)

        # PyTorch MelSpectrogram transform
        self.mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            power=2.0,
        )

    def load_audio(
        self, audio_path: str, offset_sec: float = 0.0
    ) -> torch.Tensor:
        """Loads and resamples audio from file to target sample rate.

        Args:
            audio_path: Path to .wav or audio container file
            offset_sec: Temporal shift offset in seconds (for desynchronization experiments)

        Returns:
            waveform: Tensor of shape (1, num_samples)
        """
        waveform, sr = torchaudio.load(audio_path)

        # Convert stereo to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample if needed
        if sr != self.sample_rate:
            resampler = T.Resample(orig_freq=sr, new_freq=self.sample_rate)
            waveform = resampler(waveform)

        # Apply temporal shift offset if specified
        if offset_sec != 0.0:
            shift_samples = int(offset_sec * self.sample_rate)
            if shift_samples > 0:
                # Shift forward (prepend zeros, slice end)
                waveform = F.pad(waveform, (shift_samples, 0))[:, : waveform.shape[1]]
            elif shift_samples < 0:
                # Shift backward (slice start, pad end)
                waveform = waveform[:, -shift_samples:]
                waveform = F.pad(waveform, (0, -shift_samples))

        return waveform

    def fix_length(self, waveform: torch.Tensor) -> torch.Tensor:
        """Truncates or zero-pads waveform to exactly target_samples."""
        num_samples = waveform.shape[-1]
        if num_samples > self.target_samples:
            return waveform[:, : self.target_samples]
        elif num_samples < self.target_samples:
            pad_amount = self.target_samples - num_samples
            return F.pad(waveform, (0, pad_amount))
        return waveform

    def waveform_to_mel(self, waveform: torch.Tensor) -> torch.Tensor:
        """Computes log-Mel spectrogram from 1D/2D waveform.

        Args:
            waveform: (1, num_samples) or (num_samples,)

        Returns:
            log_mel: (1, n_mels, target_frames) normalized log-Mel spectrogram
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        waveform = self.fix_length(waveform)
        mel_spec = self.mel_transform(waveform)  # (1, n_mels, time_frames)

        # Log compression: log(mel + eps)
        log_mel = torch.log(torch.clamp(mel_spec, min=1e-5))

        # Standardize / Normalize to zero-mean unit-variance
        mean = log_mel.mean()
        std = log_mel.std() + 1e-6
        norm_mel = (log_mel - mean) / std

        # Ensure exact frame dimension
        if norm_mel.shape[-1] > self.target_frames:
            norm_mel = norm_mel[:, :, : self.target_frames]
        elif norm_mel.shape[-1] < self.target_frames:
            norm_mel = F.pad(norm_mel, (0, self.target_frames - norm_mel.shape[-1]))

        return norm_mel

    def process_file(
        self, audio_path: str, offset_sec: float = 0.0
    ) -> torch.Tensor:
        """Direct file-to-spectrogram pipeline."""
        waveform = self.load_audio(audio_path, offset_sec=offset_sec)
        return self.waveform_to_mel(waveform)
