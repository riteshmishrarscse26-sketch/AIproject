"""Visualization utilities for deepfake detection evaluation.

Generates:
1. Publication-quality ROC curves
2. Confusion matrix heatmaps
3. Audio-video desynchronization sensitivity curves
4. Comparative multi-seed ablation performance bar charts with error bars (mean ± std).
"""

import os
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, auc


def plot_roc_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    save_path: str,
    title: str = "Receiver Operating Characteristic (ROC)",
    model_name: str = "Model",
):
    """Plots and saves an individual ROC curve."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=1)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color="#2b5c8f", lw=2.5, label=f"{model_name} (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="grey", lw=1.5, linestyle="--", label="Random Chance")

    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.02])
    plt.xlabel("False Positive Rate (FPR)", fontsize=12)
    plt.ylabel("True Positive Rate (TPR / Recall)", fontsize=12)
    plt.title(title, fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"[Visualization] Saved ROC curve to: {save_path}")


def plot_comparative_roc(
    curves_dict: Dict[str, Dict[str, np.ndarray]],
    save_path: str,
    title: str = "Comparative ROC Curves Across Modalities",
):
    """Plots multiple ROC curves on a single figure for ablation comparison."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(8, 6.5))

    colors = ["#2b5c8f", "#e76f51", "#2a9d8f", "#e63946", "#9b5de5"]

    for idx, (name, data) in enumerate(curves_dict.items()):
        fpr, tpr, _ = roc_curve(data["y_true"], data["y_scores"], pos_label=1)
        roc_auc = auc(fpr, tpr)
        c = colors[idx % len(colors)]
        plt.plot(fpr, tpr, color=c, lw=2.2, label=f"{name} (AUC = {roc_auc:.4f})")

    plt.plot([0, 1], [0, 1], color="grey", lw=1.5, linestyle="--", label="Random Guess (0.50)")
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.02])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"[Visualization] Saved comparative ROC curve to: {save_path}")


def plot_confusion_matrix(
    cm: List[List[int]],
    save_path: str,
    title: str = "Confusion Matrix",
    class_names: Optional[List[str]] = None,
):
    """Plots and saves an annotated confusion matrix heatmap."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if class_names is None:
        class_names = ["Real (0)", "Fake (1)"]

    cm_arr = np.array(cm)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm_arr, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title, fontsize=13, fontweight="bold")
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, fontsize=11)
    plt.yticks(tick_marks, class_names, fontsize=11)

    thresh = cm_arr.max() / 2.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            val = cm_arr[i, j]
            color = "white" if val > thresh else "black"
            plt.text(j, i, f"{val}", horizontalalignment="center", color=color, fontsize=14, fontweight="bold")

    plt.ylabel("Ground Truth", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"[Visualization] Saved confusion matrix to: {save_path}")


def plot_desynchronization_curve(
    desync_data: Dict[str, Dict[str, float]],
    save_path: str,
    title: str = "Audio-Video Desynchronization Sensitivity",
):
    """Plots anomaly score and accuracy as a function of temporal shift steps."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    shifts = []
    scores = []
    accuracies = []

    for _, v in desync_data.items():
        shifts.append(v["shift_steps"])
        scores.append(v["mean_anomaly_score"])
        accuracies.append(v.get("accuracy", 0.0) * 100)

    # Sort by shift
    sorted_indices = np.argsort(shifts)
    shifts = [shifts[i] for i in sorted_indices]
    scores = [scores[i] for i in sorted_indices]
    accuracies = [accuracies[i] for i in sorted_indices]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    color_score = "#d90429"
    ax1.set_xlabel("Temporal Shift (Steps / Frames)", fontsize=12)
    ax1.set_ylabel("Mean Anomaly Discrepancy Score", color=color_score, fontsize=12)
    ax1.plot(shifts, scores, marker="o", color=color_score, lw=2.5, label="Anomaly Discrepancy")
    ax1.tick_params(axis="y", labelcolor=color_score)
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2 = ax1.twinx()
    color_acc = "#2b5c8f"
    ax2.set_ylabel("Detection Accuracy (%)", color=color_acc, fontsize=12)
    ax2.plot(shifts, accuracies, marker="s", color=color_acc, lw=2.5, linestyle="--", label="Accuracy (%)")
    ax2.tick_params(axis="y", labelcolor=color_acc)

    plt.title(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"[Visualization] Saved desynchronization curve to: {save_path}")


def plot_ablation_barchart(
    aggregated_metrics: Dict[str, Dict[str, Dict[str, float]]],
    save_path: str,
    metric_keys: Optional[List[str]] = None,
):
    """Plots comparative performance bar chart with error bars representing mean ± std across seeds."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if metric_keys is None:
        metric_keys = ["auroc", "accuracy", "f1"]

    models = list(aggregated_metrics.keys())
    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#2b5c8f", "#2a9d8f", "#e76f51"]
    labels = ["AUROC", "Accuracy", "F1-Score"]

    for i, m_key in enumerate(metric_keys):
        means = [aggregated_metrics[m][m_key]["mean"] * 100 for m in models]
        stds = [aggregated_metrics[m][m_key]["std"] * 100 for m in models]
        ax.bar(
            x + (i - 1) * width,
            means,
            width,
            yerr=stds,
            capsize=5,
            label=labels[i],
            color=colors[i % len(colors)],
            alpha=0.9,
        )

    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title("Ablation Study: Multimodal Deepfake Detection (Mean ± Std)", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylim(50, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"[Visualization] Saved ablation bar chart to: {save_path}")
