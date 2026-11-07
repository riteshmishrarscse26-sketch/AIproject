"""THE ONLY FILE YOU NEED TO EDIT to plug in your real model and data.

I have not seen model.py or your dataset classes, so the names below are
guesses taken from your folder tree. Replace the TODO blocks.
"""
from __future__ import annotations

import importlib
import torch
import torch.nn as nn


# ----------------------------------------------------------------- toy model
class ToyAVModel(nn.Module):
    """Tiny audio-visual classifier used only by --selftest."""

    def __init__(self):
        super().__init__()
        self.v = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
                               nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(32, 16), nn.ReLU())
        self.a = nn.Sequential(nn.Conv1d(1, 8, 9, stride=4), nn.ReLU(),
                               nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(32, 16), nn.ReLU())
        self.head = nn.Linear(32 + 1, 2)

    def forward(self, video, audio):
        B, T = video.shape[:2]
        fv = self.v(video.flatten(0, 1)).view(B, T, -1)
        sync = (fv[:, 1:] - fv[:, :-1]).abs().mean((1, 2), keepdim=False)[:, None]
        fa = self.a(audio[:, None])
        return self.head(torch.cat([fv.mean(1), fa, sync], 1))


def toy_batches(n_batches=12, bs=16, T=4, H=16, W=16, L=1600, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    t = torch.arange(L) / 8000.0
    for _ in range(n_batches):
        y = torch.randint(0, 2, (bs,), generator=g)
        v = 0.5 + 0.1 * torch.randn(bs, T, 3, H, W, generator=g)
        v[y == 1] += 0.15 * torch.sin(torch.linspace(0, 6.28, W))[None, None, None, None, :]
        a = 0.05 * torch.randn(bs, L, generator=g)
        a[y == 1] += 0.2 * torch.sin(2 * 3.14159 * 440 * t)
        out.append((v.clamp(0, 1), a.clamp(-1, 1), y))
    return out


def build_toy(device):
    import torch.nn.functional as F
    model = ToyAVModel().to(device)
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    data = toy_batches(seed=0)
    for _ in range(40):
        for v, a, y in data:
            opt.zero_grad()
            F.cross_entropy(model(v.to(device), a.to(device)), y.to(device)).backward()
            opt.step()
    return model.eval(), toy_batches(seed=1, n_batches=6), 8000


# --------------------------------------------------------- your real model
class RealModelWrapper(nn.Module):
    """Make your model look like: forward(video[B,T,C,H,W], audio[B,L]) -> logits[B,2]."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, video, audio):
        # TODO: translate to your model's real signature, e.g.
        #   feats_v = self.inner.video_encoder(video)
        #   feats_a = self.inner.audio_encoder(audio_to_mel(audio))
        #   return self.inner.fusion(feats_v, feats_a)
        # IMPORTANT: every op from raw waveform/pixels to logits must be
        # differentiable. If you cache .pt features (data/features/*), the
        # attack cannot reach pixels/waveform -- attack the raw tensors in
        # data/processed/{video_frames,audio_wav} and run the encoders here.
        raise NotImplementedError


def build_real(device, ckpt="ckpts/multimodal_cross_attention_best.pth"):
    # TODO: import your real classes (guesses from your tree):
    #   from models.multimodal.cross_attention import CrossAttentionFusion
    #   from data.multimodal_dataset.fakeavceleb_dataset import FakeAVCelebDataset
    # inner = CrossAttentionFusion(...); inner.load_state_dict(torch.load(ckpt, map_location=device))
    # loader = DataLoader(FakeAVCelebDataset(split="test"), batch_size=8)
    # def to_triplet(batch): return batch["video"], batch["audio"], batch["label"]
    # return RealModelWrapper(inner).to(device).eval(), loader_of_triplets, sample_rate
    raise NotImplementedError("Edit repo_adapter.build_real() for your model")


def load(name: str, device):
    if name == "toy":
        return build_toy(device)
    if name == "real":
        return build_real(device)
    mod, fn = name.split(":")          # e.g. mypkg.mymodule:build
    return getattr(importlib.import_module(mod), fn)(device)
