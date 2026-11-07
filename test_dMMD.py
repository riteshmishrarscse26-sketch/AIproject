"""Testing script for Video Deep MMD (NSG-VD Visual Branch).

Evaluates real video NSG features against reference real bank using Deep MMD.
Saves per-sample predictions (CSV), ROC curves (PNG), and confusion matrices (PNG).
Strictly requires real feature files; no synthetic fallback.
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

from data.feature_dataset.score_feature_dataset import ScoreFeatureDataset
from models.deep_mmd import DeepMMD
from utils.metrics import evaluate_detection, print_metrics_summary
from utils.visualization import plot_confusion_matrix, plot_roc_curve


def parse_args():
    parser = argparse.ArgumentParser(description="Test Video Deep MMD (NSG-VD)")
    parser.add_argument("--config", type=str, default="configs/video.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--generation_model", type=str, default="SEINE")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output_dir", type=str, default="results/video_only")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    ckpt_path = args.checkpoint or f"ckpts/standard-{args.generation_model}-mp.pth"
    print(f"=== [NSG-VD Video] Testing on {args.generation_model} (Seed: {args.seed}) ===")

    # 1. Dataset (strict real data loader)
    test_dataset = ScoreFeatureDataset(
        feature_dir="data/features/video",
        split="test",
        generation_model=args.generation_model,
    )
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    # 2. Model
    model = DeepMMD(in_dim=256, hidden_dim=128, out_dim=64).to(device)

    eval_threshold = None
    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location=device)
        if "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"], strict=False)
            if "real_bank" in state and state["real_bank"] is not None:
                model.real_bank = state["real_bank"].to(device)
            eval_threshold = state.get("threshold", None)
        print(f"[NSG-VD Video] Loaded weights from {ckpt_path}")
    else:
        raise FileNotFoundError(
            f"[NSG-VD Video Error] Checkpoint '{ckpt_path}' not found!\n"
            f"Please train the video model first: python train_dMMD.py --generation_model {args.generation_model}"
        )

    model.eval()

    all_scores, all_labels, all_ids = [], [], []
    with torch.no_grad():
        for feat, label, s_id in test_loader:
            if feat.dim() == 3:
                feat = feat.mean(dim=1)
            feat = feat.to(device)
            scores = model.score_sample(feat)
            all_scores.extend(scores.cpu().numpy().tolist())
            all_labels.extend(label.numpy().tolist())
            all_ids.extend(list(s_id))

    metrics = evaluate_detection(np.array(all_labels), np.array(all_scores), threshold=eval_threshold)
    print_metrics_summary(metrics, title=f"Video-Only Detection Results ({args.generation_model})")

    # 1. Save per-sample predictions CSV
    preds_file = os.path.join(args.output_dir, f"predictions_video_{args.generation_model}_seed{args.seed}.csv")
    th = metrics["threshold"]
    with open(preds_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "ground_truth", "predicted_score", "predicted_label"])
        for sid, gt, sc in zip(all_ids, all_labels, all_scores):
            pred_lbl = 1 if sc >= th else 0
            writer.writerow([sid, gt, f"{sc:.6f}", pred_lbl])
    print(f"[NSG-VD Video] Saved per-sample predictions to: {preds_file}")

    # 2. Save ROC curve plot
    roc_plot_file = os.path.join(args.output_dir, f"roc_curve_{args.generation_model}_seed{args.seed}.png")
    plot_roc_curve(
        np.array(all_labels),
        np.array(all_scores),
        save_path=roc_plot_file,
        title=f"Video NSG-VD ROC Curve ({args.generation_model})",
        model_name=f"NSG-VD ({args.generation_model})",
    )

    # 3. Save confusion matrix plot
    cm_plot_file = os.path.join(args.output_dir, f"confusion_matrix_{args.generation_model}_seed{args.seed}.png")
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        save_path=cm_plot_file,
        title=f"Video NSG-VD Confusion Matrix ({args.generation_model})",
    )

    # 4. Save JSON metrics
    out_file = os.path.join(args.output_dir, f"metrics_{args.generation_model}_seed{args.seed}.json")
    with open(out_file, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"[NSG-VD Video] Saved evaluation metrics to: {out_file}")

    return metrics


if __name__ == "__main__":
    main()
