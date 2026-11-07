"""Testing script for Multimodal Audio-Visual NSG Detection.

Evaluates performance on real FakeAVCeleb test split:
- Overall detection (Real vs Fake)
- Subcategory breakdown (RVRA, FVRA, RVFA, FVFA)
- Audio-Video Desynchronization sensitivity analysis
Saves per-sample predictions (CSV), ROC curves (PNG), confusion matrices (PNG),
and desynchronization curves (PNG).
Strictly requires real data; no synthetic fallback.
"""

import argparse
import csv
import json
import os
import sys

# Ensure project root is in sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.multimodal_dataset.fakeavceleb_dataset import FakeAVCelebDataset
from data.multimodal_dataset.multimodal_dataset import MultimodalDataset
from models.multimodal.joint_mmd import JointMultimodalMMDDetector
from utils.metrics import evaluate_detection, print_metrics_summary
from utils.visualization import (
    plot_confusion_matrix,
    plot_desynchronization_curve,
    plot_roc_curve,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Test Multimodal Audio-Visual NSG Detector")
    parser.add_argument("--config", type=str, default="configs/multimodal.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--fusion_type", type=str, default="cross_attention")
    parser.add_argument("--test_desync", action="store_true", default=False)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output_dir", type=str, default="results/multimodal")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def run_evaluation(detector, loader, device):
    all_scores, all_labels, all_cats, all_ids = [], [], [], []
    with torch.no_grad():
        for v, a, bin_label, cat_idx, s_id in loader:
            v, a = v.to(device), a.to(device)
            scores = detector.score_sample(v, a)
            all_scores.extend(scores.cpu().numpy().tolist())
            all_labels.extend(bin_label.numpy().tolist())
            all_cats.extend(cat_idx.numpy().tolist())
            all_ids.extend(list(s_id))
    return np.array(all_scores), np.array(all_labels), np.array(all_cats), all_ids


def main():
    args = parse_args()
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    ckpt_path = args.checkpoint or f"ckpts/multimodal_{args.fusion_type}_best.pth"
    print(f"=== [Multimodal NSG-VD] Testing with Fusion: '{args.fusion_type}' (Seed: {args.seed}) ===")

    # 1. Dataset (strict real data loader)
    raw_test = FakeAVCelebDataset(split="test")
    test_dataset = MultimodalDataset(raw_test, target_temporal_steps=16)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    # 2. Model
    detector = JointMultimodalMMDDetector(
        video_dim=256,
        audio_dim=256,
        joint_dim=256,
        projection_dim=64,
        fusion_type=args.fusion_type,
    ).to(device)

    eval_threshold = None
    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location=device)
        if "model_state_dict" in state:
            detector.load_state_dict(state["model_state_dict"], strict=False)
        if "real_bank" in state and state["real_bank"] is not None:
            detector.deep_mmd.real_bank = state["real_bank"].to(device)
        eval_threshold = state.get("threshold", None)
        print(f"[Multimodal NSG-VD] Loaded checkpoint from {ckpt_path}")
    else:
        raise FileNotFoundError(
            f"[Multimodal NSG-VD Error] Checkpoint '{ckpt_path}' not found!\n"
            f"Please train the multimodal model first: python train_multimodal.py --fusion_type {args.fusion_type}"
        )

    detector.eval()

    # Overall Evaluation
    scores, labels, cats, sample_ids = run_evaluation(detector, test_loader, device)
    overall_metrics = evaluate_detection(labels, scores, threshold=eval_threshold)
    print_metrics_summary(overall_metrics, title=f"Overall Multimodal ({args.fusion_type})")

    # 1. Save per-sample predictions CSV
    preds_file = os.path.join(args.output_dir, f"predictions_multimodal_{args.fusion_type}_seed{args.seed}.csv")
    th = overall_metrics["threshold"]
    with open(preds_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "category", "ground_truth", "predicted_score", "predicted_label"])
        for sid, c_idx, gt, sc in zip(sample_ids, cats, labels, scores):
            cat_str = FakeAVCelebDataset.CATEGORIES[c_idx] if c_idx < len(FakeAVCelebDataset.CATEGORIES) else "Unknown"
            pred_lbl = 1 if sc >= th else 0
            writer.writerow([sid, cat_str, gt, f"{sc:.6f}", pred_lbl])
    print(f"[Multimodal NSG-VD] Saved per-sample predictions to: {preds_file}")

    # 2. Save ROC curve plot
    roc_plot_file = os.path.join(args.output_dir, f"roc_curve_{args.fusion_type}_seed{args.seed}.png")
    plot_roc_curve(
        labels,
        scores,
        save_path=roc_plot_file,
        title=f"Multimodal ROC Curve ({args.fusion_type.replace('_', ' ').title()})",
        model_name=f"Multimodal ({args.fusion_type})",
    )

    # 3. Save confusion matrix plot
    cm_plot_file = os.path.join(args.output_dir, f"confusion_matrix_{args.fusion_type}_seed{args.seed}.png")
    plot_confusion_matrix(
        overall_metrics["confusion_matrix"],
        save_path=cm_plot_file,
        title=f"Multimodal Confusion Matrix ({args.fusion_type})",
    )

    # Category Breakdown
    cat_breakdown = {}
    for cat_idx, cat_name in enumerate(FakeAVCelebDataset.CATEGORIES):
        mask = (cats == cat_idx)
        if np.any(mask):
            cat_scores = scores[mask]
            cat_labels = labels[mask]
            cat_breakdown[cat_name] = {
                "mean_score": float(np.mean(cat_scores)),
                "std_score": float(np.std(cat_scores)),
                "detection_rate": float(np.mean(cat_scores >= overall_metrics["threshold"])),
                "count": int(np.sum(mask)),
            }

    results = {
        "overall": overall_metrics,
        "category_breakdown": cat_breakdown,
        "fusion_type": args.fusion_type,
        "seed": args.seed,
    }

    # Desynchronization experiment if enabled
    if args.test_desync:
        print("\n--- Running Audio-Video Desynchronization Experiment ---")
        desync_shifts = [-4, -2, -1, 0, 1, 2, 4]  # temporal shift steps
        desync_results = {}

        for shift in desync_shifts:
            desync_dataset = MultimodalDataset(
                raw_test, target_temporal_steps=16, desync_shift_steps=shift
            )
            d_loader = DataLoader(desync_dataset, batch_size=16, shuffle=False)
            d_scores, d_labels, _, _ = run_evaluation(detector, d_loader, device)
            d_metrics = evaluate_detection(d_labels, d_scores, threshold=overall_metrics["threshold"])
            desync_results[f"shift_{shift}"] = {
                "shift_steps": shift,
                "mean_anomaly_score": float(np.mean(d_scores)),
                "accuracy": d_metrics["accuracy"],
                "f1": d_metrics["f1"],
            }
            print(f"Shift: {shift:+2d} steps | Mean Score: {np.mean(d_scores):.4f} | Acc: {d_metrics['accuracy']*100:.2f}%")

        results["desynchronization_analysis"] = desync_results

        # Plot desynchronization curve
        desync_plot_file = os.path.join(args.output_dir, f"desync_curve_{args.fusion_type}_seed{args.seed}.png")
        plot_desynchronization_curve(
            desync_results,
            save_path=desync_plot_file,
            title=f"A/V Desynchronization Sensitivity ({args.fusion_type})",
        )

    out_file = os.path.join(args.output_dir, f"metrics_{args.fusion_type}_seed{args.seed}.json")
    with open(out_file, "w") as f:
        json.dump(results, f, indent=4)
    print(f"[Multimodal NSG-VD] Saved results to: {out_file}")

    return results


if __name__ == "__main__":
    main()
