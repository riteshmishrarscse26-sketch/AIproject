"""
plot_attack_results.py
Turns results/attacks/attack_results.json into figures. Needs only matplotlib + numpy.
Usage:  python plot_attack_results.py results/attacks/attack_results.json
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_all(json_path, out_dir=None):
    r = json.load(open(json_path))
    out = Path(out_dir or Path(json_path).parent)
    out.mkdir(parents=True, exist_ok=True)
    note = r.get("meta", {}).get("note", "")
    saved = []

    # Figure 1: robust accuracy vs perturbation strength
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    a, v = r.get("audio_attack"), r.get("video_attack")
    if a:
        ax[0].plot(a["snr_db"], np.array(a["robust_acc"]) * 100, "o-", label="Audio-only attack")
        ax[0].invert_xaxis()
        ax[0].set_xlabel("Audio SNR (dB)  -> weaker attack on the left")
        ax[0].set_ylabel("Accuracy under attack (%)")
        ax[0].set_title("Attack on audio stream")
    if v:
        ax[1].plot(np.array(v["eps"]) * 255, np.array(v["robust_acc"]) * 100, "s-", color="C1",
                   label="Video-only attack")
        ax[1].set_xlabel("Pixel change budget (x/255)")
        ax[1].set_title("Attack on video frames")
    j = r.get("joint_attack")
    if j:
        ax[1].plot(np.array(j["eps_v"]) * 255, np.array(j["robust_acc"]) * 100, "^--", color="C3",
                   label="Joint audio+video attack")
    for x in ax:
        x.set_ylim(0, 105)
        x.grid(alpha=0.3)
        x.legend()
    if r.get("clean_acc") is not None:
        for x in ax:
            x.axhline(r["clean_acc"] * 100, color="gray", ls=":", label="Clean accuracy")
    fig.suptitle("Detector accuracy drops as the attack gets stronger" + (f"\n{note}" if note else ""),
                 fontsize=10)
    fig.tight_layout()
    p = out / "fig1_accuracy_vs_attack.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    saved.append(p)

    # Figure 2: audio/video desynchronisation
    d = r.get("desync")
    if d:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(d["shift_ms"], np.array(d["acc"]) * 100, "o-")
        ax.axvline(0, color="gray", ls=":")
        ax.set_xlabel("Audio shifted against video (ms)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
        ax.set_title("Effect of audio-video misalignment")
        fig.tight_layout()
        p = out / "fig2_desync.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        saved.append(p)

    # Figure 3: defenses
    df = r.get("defense")
    if df:
        names = df["names"]
        x = np.arange(len(names))
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(x - 0.2, np.array(df["clean_acc"]) * 100, 0.4, label="Clean input")
        ax.bar(x + 0.2, np.array(df["attacked_acc"]) * 100, 0.4, label="Under attack", color="C3")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15)
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        ax.set_title("Defenses vs. an attacker who knows the defense (adaptive)")
        fig.tight_layout()
        p = out / "fig3_defenses.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        saved.append(p)

    return saved


def plot_example(frame, frame_adv, wav, wav_adv, out_path, sr=16000):
    """frame: HxWx3 float [0,1]; wav: 1-D numpy arrays. Shows what the attack actually changed."""
    diff = np.abs(frame_adv - frame)
    amp = max(diff.max(), 1e-8)
    fig, ax = plt.subplots(2, 3, figsize=(12, 6))
    ax[0, 0].imshow(frame); ax[0, 0].set_title("Original frame")
    ax[0, 1].imshow(np.clip(frame_adv, 0, 1)); ax[0, 1].set_title("Attacked frame")
    ax[0, 2].imshow(diff / amp); ax[0, 2].set_title(f"Change (magnified x{1 / amp:.0f})")
    t = np.arange(len(wav)) / sr
    ax[1, 0].plot(t, wav, lw=0.5); ax[1, 0].set_title("Original audio")
    ax[1, 1].plot(t, wav_adv, lw=0.5, color="C3"); ax[1, 1].set_title("Attacked audio")
    ax[1, 2].plot(t, wav_adv - wav, lw=0.5, color="C2"); ax[1, 2].set_title("Audio change")
    for a_ in ax[0]:
        a_.axis("off")
    for a_ in ax[1]:
        a_.set_xlabel("seconds")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python plot_attack_results.py path/to/attack_results.json")
    for p in plot_all(sys.argv[1]):
        print("saved", p)
