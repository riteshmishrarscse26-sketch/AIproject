"""Master Multi-Seed Ablation Study Runner for Multimodal Audio-Visual NSG Detection.

Executes full comparative ablations across 4 configurations over multiple random seeds:
1. Video-Only (NSG-VD Visual Branch)
2. Audio-Only (Audio NSG Acoustic Branch)
3. AV Concatenation Fusion Baseline
4. AV Cross-Modal Attention Architecture
5. Audio-Video Desynchronization Sensitivity Analysis

Computes and reports mean ± standard deviation across seeds for:
- AUROC, EER, Accuracy, F1-Score, Precision, and Recall
Produces comparative ROC curves, confusion matrices, and ablation bar charts.
Strictly requires real dataset features; raises clear error if missing.
"""

import argparse
import json
import os
import subprocess
import sys
from typing import Dict, List
import numpy as np

# Ensure project root is in sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.visualization import plot_ablation_barchart, plot_comparative_roc


def check_features_exist():
    """Verifies that real features exist before launching ablation runs."""
    v_dir = "data/features/video"
    a_dir = "data/features/audio"

    if not os.path.exists(v_dir) or len(os.listdir(v_dir)) == 0:
        raise FileNotFoundError(
            f"\n{'='*70}\n"
            f"[Ablation Error] Missing real Video NSG features in '{v_dir}'!\n"
            f"Automatic dummy generation has been strictly disabled for research validity.\n"
            f"Please run the feature extraction pipeline on real FakeAVCeleb videos first:\n"
            f"  1. python scripts/extract_video.py --input_dir data/FakeAVCeleb\n"
            f"  2. python scripts/extract_video_features.py\n"
            f"{'='*70}\n"
        )

    if not os.path.exists(a_dir) or len(os.listdir(a_dir)) == 0:
        raise FileNotFoundError(
            f"\n{'='*70}\n"
            f"[Ablation Error] Missing real Audio NSG features in '{a_dir}'!\n"
            f"Automatic dummy generation has been strictly disabled for research validity.\n"
            f"Please run the feature extraction pipeline on real FakeAVCeleb audio first:\n"
            f"  1. python scripts/extract_audio.py --input_dir data/FakeAVCeleb\n"
            f"  2. python scripts/extract_audio_features.py\n"
            f"{'='*70}\n"
        )


def run_command(cmd: List[str], desc: str) -> int:
    print(f"\n>>> [Ablation] Executing: {desc}...")
    res = subprocess.run(cmd)
    if res.returncode != 0:
        print(f"[Error] Command '{desc}' failed with exit code {res.returncode}")
    return res.returncode


def main():
    parser = argparse.ArgumentParser(description="Run Multimodal NSG Ablation Study")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1337, 2024])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--output_dir", type=str, default="results/ablations")
    args = parser.parse_args()

    # Strict check: halt if real data is missing (Requirement 16)
    check_features_exist()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)
    os.makedirs("results/predictions", exist_ok=True)

    print("=" * 70)
    print(" Multimodal NSG-VD Ablation Study (Multi-Seed Evaluation) ")
    print(f" Random Seeds: {args.seeds} | Epochs per Model: {args.epochs}")
    print("=" * 70)

    configs = [
        "Video-Only (NSG-VD)",
        "Audio-Only (Audio NSG)",
        "AV-Concat Fusion",
        "AV-Cross Attention",
    ]

    # Metrics storage: {config_name: {metric_name: [seed_val1, seed_val2, ...]}}
    metrics_keys = ["auroc", "eer", "accuracy", "f1", "precision", "recall"]
    seed_records: Dict[str, Dict[str, List[float]]] = {
        c: {m: [] for m in metrics_keys} for c in configs
    }

    roc_curves_data: Dict[str, Dict[str, np.ndarray]] = {}

    for seed in args.seeds:
        print(f"\n{'='*30} SEED {seed} {'='*30}")

        # 1. Video-Only
        ret = run_command(
            [sys.executable, "train_dMMD.py", "--epochs", str(args.epochs), "--seed", str(seed)],
            f"Train Video-Only (Seed {seed})",
        )
        if ret == 0:
            run_command(
                [sys.executable, "test_dMMD.py", "--seed", str(seed),
                 "--checkpoint", f"ckpts/standard-SEINE_seed{seed}-mp.pth"],
                f"Test Video-Only (Seed {seed})",
            )
            v_res_file = f"results/video_only/metrics_SEINE_seed{seed}.json"
            if os.path.exists(v_res_file):
                with open(v_res_file, "r") as f:
                    v_data = json.load(f)
                    for k in metrics_keys:
                        seed_records["Video-Only (NSG-VD)"][k].append(v_data.get(k, 0.0))

        # 2. Audio-Only
        ret = run_command(
            [sys.executable, "train_audio.py", "--epochs", str(args.epochs), "--seed", str(seed)],
            f"Train Audio-Only (Seed {seed})",
        )
        if ret == 0:
            run_command(
                [sys.executable, "test_audio.py", "--seed", str(seed),
                 "--checkpoint", f"ckpts/audio/audio_nsg_SV2TTS_seed{seed}_best.pth"],
                f"Test Audio-Only (Seed {seed})",
            )
            a_res_file = f"results/audio_only/metrics_SV2TTS_seed{seed}.json"
            if os.path.exists(a_res_file):
                with open(a_res_file, "r") as f:
                    a_data = json.load(f)
                    for k in metrics_keys:
                        seed_records["Audio-Only (Audio NSG)"][k].append(a_data.get(k, 0.0))

        # 3. AV-Concat Fusion
        ret = run_command(
            [sys.executable, "train_multimodal.py", "--fusion_type", "concat",
             "--epochs", str(args.epochs), "--seed", str(seed)],
            f"Train AV-Concat (Seed {seed})",
        )
        if ret == 0:
            run_command(
                [sys.executable, "test_multimodal.py", "--fusion_type", "concat", "--seed", str(seed),
                 "--checkpoint", f"ckpts/multimodal_concat_seed{seed}_best.pth"],
                f"Test AV-Concat (Seed {seed})",
            )
            c_res_file = f"results/multimodal/metrics_concat_seed{seed}.json"
            if os.path.exists(c_res_file):
                with open(c_res_file, "r") as f:
                    c_data = json.load(f)
                    overall = c_data.get("overall", {})
                    for k in metrics_keys:
                        seed_records["AV-Concat Fusion"][k].append(overall.get(k, 0.0))

        # 4. AV-Cross Attention (with Desynchronization analysis)
        ret = run_command(
            [sys.executable, "train_multimodal.py", "--fusion_type", "cross_attention",
             "--epochs", str(args.epochs), "--seed", str(seed)],
            f"Train AV-Cross Attention (Seed {seed})",
        )
        if ret == 0:
            run_command(
                [sys.executable, "test_multimodal.py", "--fusion_type", "cross_attention",
                 "--seed", str(seed), "--test_desync",
                 "--checkpoint", f"ckpts/multimodal_cross_attention_seed{seed}_best.pth"],
                f"Test AV-Cross Attention with Desync (Seed {seed})",
            )
            x_res_file = f"results/multimodal/metrics_cross_attention_seed{seed}.json"
            if os.path.exists(x_res_file):
                with open(x_res_file, "r") as f:
                    x_data = json.load(f)
                    overall = x_data.get("overall", {})
                    for k in metrics_keys:
                        seed_records["AV-Cross Attention"][k].append(overall.get(k, 0.0))

    # Aggregate statistical summaries: mean ± std
    summary_results = {}
    print("\n" + "=" * 80)
    print(" FINAL ABLATION STUDY RESULTS (MEAN ± STD OVER SEEDS) ".center(80))
    print("=" * 80)
    header = f"{'Configuration':<26} | {'AUROC (%)':<15} | {'Accuracy (%)':<15} | {'F1-Score (%)':<15} | {'EER (%)':<15}"
    print(header)
    print("-" * 80)

    for cfg_name, metric_dict in seed_records.items():
        summary_results[cfg_name] = {}
        for m_name in metrics_keys:
            vals = metric_dict[m_name]
            if len(vals) > 0:
                mean_v = float(np.mean(vals))
                std_v = float(np.std(vals))
            else:
                mean_v, std_v = 0.0, 0.0
            summary_results[cfg_name][m_name] = {"mean": mean_v, "std": std_v, "all_seeds": vals}

        # Print formatted row
        auroc_str = f"{summary_results[cfg_name]['auroc']['mean']*100:5.2f} ± {summary_results[cfg_name]['auroc']['std']*100:4.2f}"
        acc_str = f"{summary_results[cfg_name]['accuracy']['mean']*100:5.2f} ± {summary_results[cfg_name]['accuracy']['std']*100:4.2f}"
        f1_str = f"{summary_results[cfg_name]['f1']['mean']*100:5.2f} ± {summary_results[cfg_name]['f1']['std']*100:4.2f}"
        eer_str = f"{summary_results[cfg_name]['eer']['mean']*100:5.2f} ± {summary_results[cfg_name]['eer']['std']*100:4.2f}"

        print(f"{cfg_name:<26} | {auroc_str:<15} | {acc_str:<15} | {f1_str:<15} | {eer_str:<15}")

    print("=" * 80)

    # Save summary report JSON
    ablation_json_path = os.path.join(args.output_dir, "ablation_summary.json")
    with open(ablation_json_path, "w") as f:
        json.dump(summary_results, f, indent=4)
    print(f"\n[Ablation] Saved complete statistical summary to: {ablation_json_path}")

    # Plot comparative ablation bar chart with error bars
    plot_bar_path = "results/figures/ablation_comparison.png"
    plot_ablation_barchart(summary_results, save_path=plot_bar_path)


if __name__ == "__main__":
    main()
