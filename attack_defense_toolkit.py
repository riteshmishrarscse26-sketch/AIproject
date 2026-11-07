"""
attack_defense_toolkit.py
Starter code for EVALUATING and HARDENING your own audio-visual deepfake detector.
Use it only on detectors you train yourself, to measure and improve robustness.

Conventions (change if yours differ):
  wav    : [B, L]  float in [-1, 1], 16 kHz
  frames : [B, T, C, H, W] float in [0, 1]
  label  : 1 = fake, 0 = real;  model(wav, frames) -> logits [B, 2]

Run `python attack_defense_toolkit.py` for a self-test on a toy model.
"""
import random
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ 0. wrapper
class E2EDetector(nn.Module):
    """Raw inputs -> logits, so gradients can flow back to the waveform and pixels.
    Your cached-feature pipeline cannot be attacked at the input level; wrap your
    real encoders + fusion here (encoders may stay frozen, they just must be differentiable)."""

    def __init__(self, audio_encoder, video_encoder, fusion_head, audio_head=None, video_head=None):
        super().__init__()
        self.audio_encoder, self.video_encoder = audio_encoder, video_encoder
        self.fusion_head = fusion_head
        self.audio_head, self.video_head = audio_head, video_head  # optional per-branch heads

    def forward(self, wav, frames):
        return self.fusion_head(self.audio_encoder(wav), self.video_encoder(frames))

    def branch_logits(self, wav, frames):
        return self.audio_head(self.audio_encoder(wav)), self.video_head(self.video_encoder(frames))


# ------------------------------------------------------------------ 1. attacks
def _pgd(loss_fn, x, eps, alpha, steps, lo=None, hi=None):
    """L-inf PGD that maximises loss_fn(x_adv)."""
    x0 = x.detach()
    xa = x0 + torch.empty_like(x0).uniform_(-eps, eps)
    if lo is not None:
        xa = xa.clamp(lo, hi)
    for _ in range(steps):
        xa.requires_grad_(True)
        (g,) = torch.autograd.grad(loss_fn(xa), xa)
        xa = xa.detach() + alpha * g.sign()
        xa = x0 + (xa - x0).clamp(-eps, eps)
        if lo is not None:
            xa = xa.clamp(lo, hi)
    return xa.detach()


def attack_audio(model, wav, frames, y, eps=2e-3, steps=10):
    """Perturb only the audio stream (video untouched)."""
    model.eval()
    return _pgd(lambda w: F.cross_entropy(model(w, frames), y), wav, eps, eps / 4, steps, -1.0, 1.0)


def attack_video(model, wav, frames, y, eps=4 / 255, steps=10):
    """Perturb only the frames (audio untouched)."""
    model.eval()
    return _pgd(lambda f: F.cross_entropy(model(wav, f), y), frames, eps, eps / 4, steps, 0.0, 1.0)


def attack_joint(model, wav, frames, y, eps_a=2e-3, eps_v=4 / 255, steps=10):
    """Perturb both streams at once."""
    model.eval()
    wa = (wav + torch.empty_like(wav).uniform_(-eps_a, eps_a)).clamp(-1, 1)
    fa = (frames + torch.empty_like(frames).uniform_(-eps_v, eps_v)).clamp(0, 1)
    for _ in range(steps):
        wa.requires_grad_(True)
        fa.requires_grad_(True)
        loss = F.cross_entropy(model(wa, fa), y)
        gw, gf = torch.autograd.grad(loss, [wa, fa])
        wa = (wav + (wa.detach() + eps_a / 4 * gw.sign() - wav).clamp(-eps_a, eps_a)).clamp(-1, 1)
        fa = (frames + (fa.detach() + eps_v / 4 * gf.sign() - frames).clamp(-eps_v, eps_v)).clamp(0, 1)
    return wa.detach(), fa.detach()


def desync_audio(wav, shift_ms, sr=16000):
    """Shift audio against video (positive = audio delayed). Zero-padded, same length."""
    k = int(sr * shift_ms / 1000)
    L = wav.shape[-1]
    if k > 0:
        return F.pad(wav, (k, 0))[..., :L]
    if k < 0:
        return F.pad(wav, (0, -k))[..., -k:]
    return wav


def snr_db(clean, adv):
    noise = adv - clean
    return 10 * torch.log10(clean.pow(2).mean() / noise.pow(2).mean().clamp_min(1e-12)).item()


@torch.no_grad()
def attack_success_rate(model, wav, frames, y, wav_adv, frames_adv):
    """Among fakes the model got right on clean input, the share it now calls real."""
    model.eval()
    p0 = model(wav, frames).argmax(1)
    p1 = model(wav_adv, frames_adv).argmax(1)
    ok = (p0 == y) & (y == 1)
    if ok.sum() == 0:
        return float("nan")
    return ((p1 != y) & ok).sum().item() / ok.sum().item()


# ------------------------------------------------------------------ 2. defenses
def modality_dropout(a_feat, v_feat, p=0.15):
    """Training-time: randomly blank one modality's features so fusion cannot lean on a single stream."""
    if random.random() < p:
        if random.random() < 0.5:
            a_feat = torch.zeros_like(a_feat)
        else:
            v_feat = torch.zeros_like(v_feat)
    return a_feat, v_feat


def adv_train_step(model, opt, wav, frames, y, eps_a=1e-3, eps_v=2 / 255, steps=3, adv_frac=0.5):
    """Mixed clean + adversarial batch. Keep adv_frac < 1 and eps small: adversarial training can
    hurt cross-dataset accuracy (sheet #23), so always re-check on an unseen dataset."""
    n = int(len(y) * adv_frac)
    if n > 0:
        wa, fa = attack_joint(model, wav[:n], frames[:n], y[:n], eps_a, eps_v, steps)
        wav, frames = torch.cat([wa, wav[n:]]), torch.cat([fa, frames[n:]])
    model.train()
    loss = F.cross_entropy(model(wav, frames), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()


def fft_lowpass(wav, sr, cutoff_hz):
    spec = torch.fft.rfft(wav, dim=-1)
    freqs = torch.fft.rfftfreq(wav.shape[-1], d=1.0 / sr).to(wav.device)
    return torch.fft.irfft(spec * (freqs <= cutoff_hz).to(spec.dtype), n=wav.shape[-1], dim=-1)


def down_up(frames, scale):
    B, T, C, H, W = frames.shape
    x = frames.reshape(B * T, C, H, W)
    x = F.interpolate(x, scale_factor=1 / scale, mode="bilinear", align_corners=False)
    x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
    return x.reshape(B, T, C, H, W)


class PurifiedModel(nn.Module):
    """Randomised input purification (low-pass audio, down/up-scale frames) in front of the detector.
    It is differentiable, so attacking THIS wrapper is an adaptive attack. Always report both
    non-adaptive and adaptive numbers (sheet #5 and #9 only tested non-adaptive defenses)."""

    def __init__(self, model, sr=16000, cutoffs=(4000, 6000, 8000), scales=(1.0, 1.5, 2.0)):
        super().__init__()
        self.model, self.sr, self.cutoffs, self.scales = model, sr, cutoffs, scales

    def forward(self, wav, frames):
        wav = fft_lowpass(wav, self.sr, random.choice(self.cutoffs))
        s = random.choice(self.scales)
        if s != 1.0:
            frames = down_up(frames, s)
        return self.model(wav, frames)


@torch.no_grad()
def smoothed_predict(model, wav, frames, sigma=0.005, n=20):
    """Randomised smoothing on audio: average fake-probability over Gaussian-noised copies."""
    model.eval()
    probs = torch.stack([
        F.softmax(model(wav + sigma * torch.randn_like(wav), frames), dim=1) for _ in range(n)
    ]).mean(0)
    return probs.argmax(1), probs


@torch.no_grad()
def branch_disagreement(model, wav, frames):
    """|P_fake(audio branch) - P_fake(video branch)|. A single-stream attack tends to move one
    branch only, so large disagreement can flag tampering. Needs audio_head/video_head."""
    model.eval()
    la, lv = model.branch_logits(wav, frames)
    return (F.softmax(la, 1)[:, 1] - F.softmax(lv, 1)[:, 1]).abs()


def calibrate_threshold(scores_clean, tpr=0.95):
    """Pick a flagging threshold that keeps `tpr` of clean samples unflagged."""
    return torch.quantile(scores_clean, tpr).item()


# ------------------------------------------------------------------ self-test
class _ToyAudioEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(1, 8, 64, stride=32)

    def forward(self, w):
        return self.c(w.unsqueeze(1)).abs().mean(-1)


class _ToyVideoEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(3, 8, 3, stride=2)

    def forward(self, f):
        B, T, C, H, W = f.shape
        return self.c(f.reshape(B * T, C, H, W)).abs().mean((1, 2, 3)).reshape(B, T).mean(1, keepdim=True).repeat(1, 8)


if __name__ == "__main__":
    torch.manual_seed(0)
    random.seed(0)
    ae, ve = _ToyAudioEnc(), _ToyVideoEnc()
    model = E2EDetector(ae, ve, nn.Sequential(nn.Linear(16, 2)),
                        audio_head=nn.Linear(8, 2), video_head=nn.Linear(8, 2))
    # the toy fusion head takes concatenated features
    model.forward = lambda w, f: model.fusion_head(torch.cat([ae(w), ve(f)], 1))
    B = 8
    wav = torch.rand(B, 16000) * 0.2 - 0.1
    frames = torch.rand(B, 4, 3, 32, 32)
    y = torch.randint(0, 2, (B,))

    opt = torch.optim.Adam(model.parameters(), 1e-2)
    for _ in range(60):  # fit the toy model a little
        model.train()
        loss = F.cross_entropy(model(wav, frames), y)
        opt.zero_grad(); loss.backward(); opt.step()

    wa = attack_audio(model, wav, frames, y)
    fa = attack_video(model, wav, frames, y)
    wj, fj = attack_joint(model, wav, frames, y)
    print("ASR audio-only :", attack_success_rate(model, wav, frames, y, wa, frames))
    print("ASR video-only :", attack_success_rate(model, wav, frames, y, wav, fa))
    print("ASR joint      :", attack_success_rate(model, wav, frames, y, wj, fj))
    print("audio SNR (dB) :", round(snr_db(wav, wa), 1))
    print("desync +100 ms shape ok:", desync_audio(wav, 100).shape == wav.shape,
          "| -100 ms shape ok:", desync_audio(wav, -100).shape == wav.shape)
    print("adv_train_step loss:", round(adv_train_step(model, opt, wav, frames, y), 4))
    pm = PurifiedModel(model)
    wj2, fj2 = attack_joint(pm, wav, frames, y)  # adaptive attack through the defense
    print("ASR adaptive vs purified:", attack_success_rate(pm, wav, frames, y, wj2, fj2))
    print("smoothed pred shape:", smoothed_predict(model, wav, frames)[0].shape)
    clean_s = branch_disagreement(model, wav, frames)
    thr = calibrate_threshold(clean_s)
    print("disagreement flag rate on adv:", (branch_disagreement(model, wj, fj) > thr).float().mean().item())
    print("self-test finished")
