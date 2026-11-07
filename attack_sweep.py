"""
attack_sweep.py  - put in scripts/ (or the project root) next to attack_defense_toolkit.py
Runs: audio attack, video attack, joint attack, desync, defenses -> JSON -> figures.

You must fill in ONE function: load_model_and_data()  (see ADAPTER below).
Run:  python attack_sweep.py --max-batches 5
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from attack_defense_toolkit import (attack_audio, attack_video, attack_joint, desync_audio,
                                    snr_db, PurifiedModel)
from plot_attack_results import plot_all, plot_example

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# =============================== ADAPTER: edit this =========================================
def load_model_and_data():
    """Return (model, loader).
    model : nn.Module with model(wav, frames) -> logits [B, 2]   (class 1 = fake)
            wav    [B, L]  float in [-1, 1], 16 kHz  (RAW audio, not cached features)
            frames [B, T, C, H, W] float in [0, 1]    (RAW frames)
    loader: iterable of (wav, frames, label) batches; use small batches (2-8).
    Wrap your audio encoder + video encoder + cross-attention fusion in attack_defense_toolkit.E2EDetector,
    load ckpts/multimodal_cross_attention_seed42_best.pth into it, and reuse your dataset class
    (data/multimodal_dataset/fakeavceleb_dataset.py) but return raw wav/frames.
    """
    raise NotImplementedError("Fill in load_model_and_data() for your project")


# =============================================================================================
class SmoothedModel(nn.Module):
    """Averages predictions over noisy copies of the audio (randomised smoothing)."""

    def __init__(self, model, sigma=0.005, n=8):
        super().__init__()
        self.model, self.sigma, self.n = model, sigma, n

    def forward(self, wav, frames):
        p = torch.stack([F.softmax(self.model(wav + self.sigma * torch.randn_like(wav), frames), 1)
                         for _ in range(self.n)]).mean(0)
        return torch.log(p.clamp_min(1e-8))


def evaluate(model, loader, attack, max_batches):
    """attack(model, wav, frames, y) -> (wav_adv, frames_adv). attack=None means clean."""
    model.eval()
    n = c = 0
    snrs = []
    for i, (wav, frames, y) in enumerate(loader):
        if i >= max_batches:
            break
        wav, frames, y = wav.to(DEV), frames.to(DEV), y.to(DEV)
        if attack is not None:
            wav_a, frames_a = attack(model, wav, frames, y)
            snrs.append(snr_db(wav, wav_a))
        else:
            wav_a, frames_a = wav, frames
        with torch.no_grad():
            pred = model(wav_a, frames_a).argmax(1)
        n += len(y)
        c += (pred == y).sum().item()
    return c / max(n, 1), (float(np.mean(snrs)) if snrs else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-batches", type=int, default=5)
    ap.add_argument("--out", default="results/attacks")
    ap.add_argument("--advtrained", default=None, help="optional: path to adversarially trained checkpoint")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mb = args.max_batches

    model, loader = load_model_and_data()
    model.to(DEV).eval()
    res = {"meta": {"note": "Small-sample run - illustrative only", "max_batches": mb}}

    res["clean_acc"], _ = evaluate(model, loader, None, mb)
    print("clean accuracy:", res["clean_acc"])

    # 1) audio-only attack, several strengths
    a = {"eps": [5e-4, 1e-3, 2e-3, 4e-3], "snr_db": [], "robust_acc": []}
    for e in a["eps"]:
        acc, snr = evaluate(model, loader, lambda m, w, f, y, e=e: (attack_audio(m, w, f, y, eps=e), f), mb)
        a["robust_acc"].append(acc); a["snr_db"].append(snr)
        print(f"audio eps={e}: acc={acc:.3f} snr={snr:.1f} dB")
    res["audio_attack"] = a

    # 2) video-only attack
    v = {"eps": [1 / 255, 2 / 255, 4 / 255, 8 / 255], "robust_acc": []}
    for e in v["eps"]:
        acc, _ = evaluate(model, loader, lambda m, w, f, y, e=e: (w, attack_video(m, w, f, y, eps=e)), mb)
        v["robust_acc"].append(acc)
        print(f"video eps={e * 255:.0f}/255: acc={acc:.3f}")
    res["video_attack"] = v

    # 3) joint attack (audio eps fixed, video eps varies)
    j = {"eps_v": v["eps"], "robust_acc": []}
    for e in j["eps_v"]:
        acc, _ = evaluate(model, loader, lambda m, w, f, y, e=e: attack_joint(m, w, f, y, 2e-3, e), mb)
        j["robust_acc"].append(acc)
    res["joint_attack"] = j

    # 4) desync: shift audio against video
    d = {"shift_ms": [-400, -200, -100, 0, 100, 200, 400], "acc": []}
    for s in d["shift_ms"]:
        acc, _ = evaluate(model, loader, lambda m, w, f, y, s=s: (desync_audio(w, s), f), mb)
        d["acc"].append(acc)
    res["desync"] = d

    # 5) defenses vs an attacker who attacks THROUGH the defense (adaptive)
    defenses = {"No defense": model, "Purification": PurifiedModel(model).to(DEV),
                "Smoothing": SmoothedModel(model).to(DEV)}
    if args.advtrained:
        # TODO: build a second model like load_model_and_data() does, load args.advtrained into it,
        # then add it:  defenses["Adversarial training"] = adv_model.to(DEV).eval()
        print("NOTE: adversarially trained model not wired in yet; skipping it.")
    names, clean_l, att_l = [], [], []
    for name, m in defenses.items():
        clean_acc, _ = evaluate(m, loader, None, mb)
        att_acc, _ = evaluate(m, loader, lambda mm, w, f, y: attack_joint(mm, w, f, y, 2e-3, 4 / 255), mb)
        names.append(name); clean_l.append(clean_acc); att_l.append(att_acc)
        print(f"{name}: clean={clean_acc:.3f}  attacked={att_acc:.3f}")
    res["defense"] = {"names": names, "clean_acc": clean_l, "attacked_acc": att_l}

    # 6) one example figure of what the attack changes
    wav, frames, y = next(iter(loader))
    wav, frames, y = wav[:1].to(DEV), frames[:1].to(DEV), y[:1].to(DEV)
    wa, fa = attack_joint(model, wav, frames, y, 2e-3, 4 / 255)
    plot_example(frames[0, 0].permute(1, 2, 0).cpu().numpy(), fa[0, 0].permute(1, 2, 0).cpu().numpy(),
                 wav[0].cpu().numpy(), wa[0].cpu().numpy(), out / "fig4_example.png")

    json.dump(res, open(out / "attack_results.json", "w"), indent=2)
    for p in plot_all(out / "attack_results.json"):
        print("saved", p)


if __name__ == "__main__":
    main()
