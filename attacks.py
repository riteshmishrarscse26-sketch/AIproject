"""White-box attacks for audio-visual deepfake detectors.

Conventions (change nothing here; adapt your model in repo_adapter.py):
    video : (B, T, C, H, W) float in [0, 1]
    audio : (B, L)          float in [-1, 1]  (raw waveform)
    y     : (B,)            long, 1 = fake, 0 = real
    model : callable (video, audio) -> logits (B, 2)

Threat model: the attacker wants fakes classified as real ("evade").
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Optional

import torch
import torch.nn.functional as F

Penalty = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass
class AttackConfig:
    mode: str = "joint"              # "video" | "audio" | "joint"
    eps_video: float = 8 / 255       # L-inf budget on pixels in [0, 1]
    eps_audio: float = 0.005         # L-inf budget on waveform in [-1, 1]
    steps: int = 10
    alpha_video: Optional[float] = None   # default 2.5 * eps / steps
    alpha_audio: Optional[float] = None
    random_start: bool = True
    goal: str = "evade"              # "evade" (fake -> real) | "untargeted"
    fake_label: int = 1
    eot_samples: int = 1             # >1 for stochastic models/defenses
    penalty_weight: float = 0.0      # weight of the optional extra penalty


def objective(logits: torch.Tensor, y: torch.Tensor, cfg: AttackConfig) -> torch.Tensor:
    """Per-sample score the attacker MAXIMISES."""
    if cfg.goal == "evade":
        target = torch.full_like(y, 1 - cfg.fake_label)
        return -F.cross_entropy(logits, target, reduction="none")
    if cfg.goal == "untargeted":
        return F.cross_entropy(logits, y, reduction="none")
    raise ValueError(f"unknown goal {cfg.goal}")


def _project(delta, x, eps, lo, hi):
    delta = delta.clamp(-eps, eps)
    return (x + delta).clamp(lo, hi) - x


def pgd_attack(model, video, audio, y, cfg: AttackConfig,
               extra_penalty: Optional[Penalty] = None):
    """L-inf PGD on video, audio or both. FGSM = steps=1, random_start=False,
    alpha = eps. Returns (adv_video, adv_audio), both detached."""
    was_training = model.training
    model.eval()
    video, audio, y = video.detach(), audio.detach(), y.detach()
    use_v = cfg.mode in ("video", "joint")
    use_a = cfg.mode in ("audio", "joint")
    if not (use_v or use_a):
        raise ValueError("mode must be video, audio or joint")
    ev, ea = cfg.eps_video, cfg.eps_audio
    av = cfg.alpha_video or 2.5 * ev / cfg.steps
    aa = cfg.alpha_audio or 2.5 * ea / cfg.steps

    dv = torch.zeros_like(video)
    da = torch.zeros_like(audio)
    if cfg.random_start:
        if use_v:
            dv = _project(torch.empty_like(video).uniform_(-ev, ev), video, ev, 0.0, 1.0)
        if use_a:
            da = _project(torch.empty_like(audio).uniform_(-ea, ea), audio, ea, -1.0, 1.0)

    best_score = torch.full((video.shape[0],), -float("inf"), device=video.device)
    best_v, best_a = (video + dv).clone(), (audio + da).clone()

    def score_fn(v_adv, a_adv, dv_, da_):
        logits = model(v_adv, a_adv)
        s = objective(logits, y, cfg)
        if extra_penalty is not None and cfg.penalty_weight > 0:
            s = s - cfg.penalty_weight * extra_penalty(v_adv, a_adv, dv_, da_)
        return s

    for _ in range(cfg.steps):
        dv = dv.detach().requires_grad_(use_v)
        da = da.detach().requires_grad_(use_a)
        gv = torch.zeros_like(video)
        ga = torch.zeros_like(audio)
        score_acc = torch.zeros_like(best_score)
        for _e in range(cfg.eot_samples):
            with torch.enable_grad():
                v_adv = (video + dv).clamp(0, 1)
                a_adv = (audio + da).clamp(-1, 1)
                s = score_fn(v_adv, a_adv, dv, da)
                inputs = [t for t, u in ((dv, use_v), (da, use_a)) if u]
                grads = torch.autograd.grad(s.sum(), inputs)
            gi = iter(grads)
            if use_v:
                gv += next(gi) / cfg.eot_samples
            if use_a:
                ga += next(gi) / cfg.eot_samples
            score_acc += s.detach() / cfg.eot_samples
        better = score_acc > best_score
        best_score = torch.where(better, score_acc, best_score)
        bv = better.view(-1, *([1] * (video.dim() - 1)))
        ba = better.view(-1, *([1] * (audio.dim() - 1)))
        best_v = torch.where(bv, (video + dv).clamp(0, 1).detach(), best_v)
        best_a = torch.where(ba, (audio + da).clamp(-1, 1).detach(), best_a)
        with torch.no_grad():
            if use_v:
                dv = _project(dv + av * gv.sign(), video, ev, 0.0, 1.0)
            if use_a:
                da = _project(da + aa * ga.sign(), audio, ea, -1.0, 1.0)

    with torch.no_grad():  # score the final iterate too
        v_adv = (video + dv).clamp(0, 1)
        a_adv = (audio + da).clamp(-1, 1)
        s = score_fn(v_adv, a_adv, dv, da)
        better = s > best_score
        bv = better.view(-1, *([1] * (video.dim() - 1)))
        ba = better.view(-1, *([1] * (audio.dim() - 1)))
        best_v = torch.where(bv, v_adv, best_v)
        best_a = torch.where(ba, a_adv, best_a)

    model.train(was_training)
    return best_v.detach(), best_a.detach()


def fgsm_attack(model, video, audio, y, cfg: AttackConfig):
    one = replace(cfg, steps=1, random_start=False,
                  alpha_video=cfg.eps_video, alpha_audio=cfg.eps_audio)
    return pgd_attack(model, video, audio, y, one)


# ---------------------------------------------------------------- desync

def shift_audio(audio: torch.Tensor, shift_samples: int) -> torch.Tensor:
    """Positive = audio delayed relative to video, negative = advanced.
    Zero padded, same length."""
    if shift_samples == 0:
        return audio
    L = audio.shape[-1]
    s = int(shift_samples)
    if abs(s) >= L:
        return torch.zeros_like(audio)
    if s > 0:
        return F.pad(audio, (s, 0))[..., :L]
    return F.pad(audio[..., -s:], (0, -s))


@torch.no_grad()
def desync_attack(model, video, audio, y, shifts_ms, sr: int,
                  cfg: Optional[AttackConfig] = None):
    """Pick, per sample, the audio shift that best helps the attacker.
    Optionally follow with PGD (pass cfg). Returns (video, audio_adv, shifts_ms_chosen)."""
    cfg = cfg or AttackConfig(goal="evade")
    model.eval()
    best = torch.full((video.shape[0],), -float("inf"), device=video.device)
    best_audio = audio.clone()
    chosen = torch.zeros(video.shape[0], device=video.device)
    for ms in shifts_ms:
        a_s = shift_audio(audio, int(round(ms * sr / 1000.0)))
        s = objective(model(video, a_s), y, cfg)
        better = s > best
        best = torch.where(better, s, best)
        mask = better.view(-1, 1)
        best_audio = torch.where(mask, a_s, best_audio)
        chosen = torch.where(better, torch.full_like(chosen, float(ms)), chosen)
    return video, best_audio, chosen


def desync_then_pgd(model, video, audio, y, shifts_ms, sr, cfg: AttackConfig,
                    extra_penalty: Optional[Penalty] = None):
    v, a, _ = desync_attack(model, video, audio, y, shifts_ms, sr, cfg)
    with torch.enable_grad():
        return pgd_attack(model, v, a, y, cfg, extra_penalty)


# ------------------------------------------------ physics-aware adaptive term

def temporal_coherence_penalty(video_adv, audio_adv, dv, da) -> torch.Tensor:
    """PROXY for a physics-aware adaptive attacker. Penalises perturbations
    that change from frame to frame, so the attack keeps temporal coherence
    (small d(delta)/dt). It is NOT the NSG statistic. To attack NSG-VD itself,
    pass a penalty that recomputes your NSG features on video_adv and measures
    their distance to the clean NSG features."""
    if dv.shape[1] < 2:
        return torch.zeros(dv.shape[0], device=dv.device)
    return (dv[:, 1:] - dv[:, :-1]).abs().flatten(1).mean(1)


# ---------------------------------------------------------------- metrics

def snr_db(clean: torch.Tensor, adv: torch.Tensor) -> torch.Tensor:
    num = clean.pow(2).flatten(1).sum(1) + 1e-12
    den = (adv - clean).pow(2).flatten(1).sum(1) + 1e-12
    return 10 * torch.log10(num / den)


def linf(clean: torch.Tensor, adv: torch.Tensor) -> torch.Tensor:
    return (adv - clean).abs().flatten(1).amax(1)
