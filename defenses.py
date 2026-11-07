"""Differentiable input defenses + adversarial training for AV detectors.
All defenses are differentiable (or use a straight-through estimator) so an
ADAPTIVE attacker can attack through them. Always report both
non-adaptive (attack the bare model) and adaptive (attack the defended model)."""
from __future__ import annotations

from dataclasses import replace
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from attacks import AttackConfig, pgd_attack


def _gauss_kernel2d(k: int, device, dtype):
    sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8
    ax = torch.arange(k, device=device, dtype=dtype) - (k - 1) / 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])


def smooth_video(video: torch.Tensor, k: int = 3) -> torch.Tensor:
    """Per-frame Gaussian blur (spatial). k odd; k<=1 = identity."""
    if k <= 1:
        return video
    B, T, C, H, W = video.shape
    x = video.reshape(B * T, C, H, W)
    ker = _gauss_kernel2d(k, x.device, x.dtype)[None, None].repeat(C, 1, 1, 1)
    x = F.pad(x, (k // 2,) * 4, mode="reflect")
    x = F.conv2d(x, ker, groups=C)
    return x.reshape(B, T, C, H, W)


def smooth_video_temporal(video: torch.Tensor, k: int = 3) -> torch.Tensor:
    """Moving average over frames. Can erase real temporal cues: ablate it."""
    if k <= 1:
        return video
    B, T, C, H, W = video.shape
    x = video.permute(0, 2, 3, 4, 1).reshape(-1, 1, T)
    x = F.avg_pool1d(F.pad(x, (k // 2, k // 2), mode="replicate"), k, stride=1)
    return x.reshape(B, C, H, W, T).permute(0, 4, 1, 2, 3)


def smooth_audio(audio: torch.Tensor, k: int = 5) -> torch.Tensor:
    """Moving-average low-pass on the waveform (input smoothing, cf. Wu et al.)."""
    if k <= 1:
        return audio
    x = F.pad(audio[:, None], (k // 2, k // 2), mode="replicate")
    return F.avg_pool1d(x, k, stride=1)[:, 0]


def _ste_round(x):
    return x + (torch.round(x) - x).detach()


def bit_depth_video(video: torch.Tensor, bits: int = 5) -> torch.Tensor:
    lv = 2 ** bits - 1
    return _ste_round(video * lv) / lv


def bit_depth_audio(audio: torch.Tensor, bits: int = 10) -> torch.Tensor:
    lv = 2 ** bits - 1
    return _ste_round((audio + 1) / 2 * lv) / lv * 2 - 1


class DefendedModel(nn.Module):
    """Wraps a model with input-transformation defenses."""

    def __init__(self, model: nn.Module, video_blur: int = 0, video_temporal: int = 0,
                 audio_smooth: int = 0, video_bits: int = 0, audio_bits: int = 0):
        super().__init__()
        self.model = model
        self.cfg = dict(video_blur=video_blur, video_temporal=video_temporal,
                        audio_smooth=audio_smooth, video_bits=video_bits, audio_bits=audio_bits)

    def forward(self, video, audio):
        c = self.cfg
        if c["video_bits"]:
            video = bit_depth_video(video, c["video_bits"])
        if c["video_blur"] > 1:
            video = smooth_video(video, c["video_blur"])
        if c["video_temporal"] > 1:
            video = smooth_video_temporal(video, c["video_temporal"])
        if c["audio_bits"]:
            audio = bit_depth_audio(audio, c["audio_bits"])
        if c["audio_smooth"] > 1:
            audio = smooth_audio(audio, c["audio_smooth"])
        return self.model(video, audio)


def adv_train_epoch(model, loader, optimizer, attack_cfg: AttackConfig, device,
                    adv_ratio: float = 0.5, fn=lambda b: b):
    """One epoch of PGD adversarial training (Madry-style, mixed with clean loss).
    Uses an UNTARGETED loss during training. `fn` maps a raw batch to
    (video, audio, y). Keep attack_cfg.steps small (3-5) for speed."""
    cfg = replace(attack_cfg, goal="untargeted")
    total, n = 0.0, 0
    for batch in loader:
        v, a, y = [t.to(device) for t in fn(batch)]
        v_adv, a_adv = pgd_attack(model, v, a, y, cfg)
        model.train()
        optimizer.zero_grad()
        loss = (1 - adv_ratio) * F.cross_entropy(model(v, a), y) \
            + adv_ratio * F.cross_entropy(model(v_adv, a_adv), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * y.numel()
        n += y.numel()
    return total / max(n, 1)
