"""Master runner script for Multimodal Audio-Visual NSG Detection.

Runs:
1. Feature-Concatenation Multimodal Baseline
2. Cross-Modal Attention Architecture
3. Audio-Visual Desynchronization Sensitivity Analysis
4. Aggregates results across Video, Audio, and Multimodal configurations into a unified report.
Strictly requires real data/features; halts with error if absent.
"""

import json
import os
import subprocess
import sys
import matplotlib.pyplot as plt
import numpy as np


def run_command(cmd, desc):
    print(f"\n>>> Running: {desc}...")
    res = subprocess.run(cmd)
    if res.returncode != 0:
        print(f"[Error] Command {desc} failed with exit code {res.returncode}. Halting pipeline.")
        sys.exit(res.returncode)
    return res.returncode


def generate_comparison_plot(summary_data, save_path="results/figures/multimodal_comparison.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    models = list(summary_data.keys())
    aurocs = [summary_data[m].get("auroc", 0.0) * 100 for m in models]
    accuracies = [summary_data[m].get("accuracy", 0.0) * 100 for m in models]
    f1s = [summary_data[m].get("f1", 0.0) * 100 for m in models]

    x = np.arange(len(models))
    width = 0.25

    plt.figure(figsize=(10, 6))
    plt.bar(x - width, aurocs, width, label="AUROC (%)", color="#2b5c8f")
    plt.bar(x, accuracies, width, label="Accuracy (%)", color="#469b88")
    plt.bar(x + width, f1s, width, label="F1-Score (%)", color="#e76f51")

    plt.ylabel("Performance (%)", fontsize=12)
    plt.title("Comparative Performance Across Modalities & Fusion Strategies", fontsize=14, fontweight="bold")
    plt.xticks(x, models, fontsize=11)
    plt.ylim(50, 105)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"[Summary] Saved comparison plot to: {save_path}")


def main():
    print("=" * 65)
    print(" Multimodal Audio-Visual NSG Detection Pipeline ")
    print("=" * 65)

    # Verify features exist
    v_dir = "data/features/video"
    a_dir = "data/features/audio"
    if not os.path.exists(v_dir) or len(os.listdir(v_dir)) == 0:
        print(f"[Error] Video features missing in '{v_dir}'. Please extract real features first.")
        sys.exit(1)
    if not os.path.exists(a_dir) or len(os.listdir(a_dir)) == 0:
        print(f"[Error] Audio features missing in '{a_dir}'. Please extract real features first.")
        sys.exit(1)

    # 1. Concat Fusion
    run_command(
        [sys.executable, "train_multimodal.py", "--fusion_type", "concat", "--epochs", "15"],
        "Training Concat Fusion",
    )
    run_command(
        [sys.executable, "test_multimodal.py", "--fusion_type", "concat"],
        "Testing Concat Fusion",
    )

    # 2. Cross-Modal Attention Fusion (with Desynchronization analysis)
    run_command(
        [sys.executable, "train_multimodal.py", "--fusion_type", "cross_attention", "--epochs", "15"],
        "Training Cross-Modal Attention",
    )
    run_command(
        [sys.executable, "test_multimodal.py", "--fusion_type", "cross_attention", "--test_desync"],
        "Testing Cross-Modal Attention with Desynchronization",
    )

    # 3. Aggregate all results
    summary = {}
    paths = {
        "Video-Only (NSG-VD)": "results/video_only/metrics_SEINE.json",
        "Audio-Only (Audio NSG)": "results/audio_only/metrics_SV2TTS.json",
        "AV-Concat Fusion": "results/multimodal/metrics_concat.json",
        "AV-Cross Attention": "results/multimodal/metrics_cross_attention.json",
    }

    for name, p in paths.items():
        if os.path.exists(p):
            with open(p, "r") as f:
                data = json.load(f)
                if "overall" in data:
                    summary[name] = data["overall"]
                else:
                    summary[name] = data

    print("\n" + "=" * 70)
    print(" MULTIMODAL DEEPFAKE DETECTION BENCHMARK SUMMARY ")
    print("=" * 70)
    print(f"{'Method / Configuration':<28} | {'AUROC':<9} | {'Accuracy':<9} | {'F1-Score':<9} | {'EER':<9}")
    print("-" * 70)
    for name, m in summary.items():
        print(
            f"{name:<28} | {m.get('auroc', 0)*100:6.2f}%  | {m.get('accuracy', 0)*100:6.2f}%  | {m.get('f1', 0)*100:6.2f}%  | {m.get('eer', 0)*100:6.2f}%"
        )
    print("=" * 70)

    summary_file = "results/multimodal/all_experiments_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"[Summary] Saved benchmark summary to: {summary_file}")

    if len(summary) > 0:
        generate_comparison_plot(summary)


if __name__ == "__main__":
    main()
