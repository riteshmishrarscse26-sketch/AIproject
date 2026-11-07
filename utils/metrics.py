"""Evaluation metrics for deepfake detection.

Computes:
- AUROC (Area Under Receiver Operating Characteristic Curve)
- Accuracy, Precision, Recall, F1-Score
- EER (Equal Error Rate) and optimal decision threshold
"""

from typing import Dict, Optional, Tuple, Union
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)
import torch


def compute_eer(labels: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    """Computes Equal Error Rate (EER) where False Positive Rate == False Negative Rate."""
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr

    # Point where |fpr - fnr| is minimized
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2.0
    best_threshold = thresholds[idx]
    return float(eer), float(best_threshold)


def evaluate_detection(
    labels: Union[np.ndarray, torch.Tensor],
    scores: Union[np.ndarray, torch.Tensor],
    threshold: Optional[float] = None,
) -> Dict[str, float]:
    """Comprehensive evaluation of deepfake detection performance.

    Args:
        labels: Ground truth binary labels (0: Real, 1: Fake)
        scores: Anomaly / detection scores (higher => more fake)
        threshold: Decision threshold. If None, computes optimal EER threshold.

    Returns:
        Dictionary of metrics: auroc, eer, accuracy, f1, precision, recall, threshold.
    """
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    if isinstance(scores, torch.Tensor):
        scores = scores.cpu().numpy()

    labels = labels.astype(int)
    scores = np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=-1.0)

    try:
        auroc = float(roc_auc_score(labels, scores))
    except Exception:
        auroc = 0.5

    eer, opt_thresh = compute_eer(labels, scores)

    th = threshold if threshold is not None else opt_thresh
    preds = (scores >= th).astype(int)

    acc = float(accuracy_score(labels, preds))
    f1 = float(f1_score(labels, preds, zero_division=0))
    prec = float(precision_score(labels, preds, zero_division=0))
    rec = float(recall_score(labels, preds, zero_division=0))

    cm = confusion_matrix(labels, preds, labels=[0, 1])

    return {
        "auroc": auroc,
        "eer": eer,
        "accuracy": acc,
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "threshold": float(th),
        "confusion_matrix": cm.tolist(),
    }


def print_metrics_summary(metrics: Dict[str, float], title: str = "Evaluation Results"):
    """Prints a formatted evaluation metrics table."""
    print(f"\n{'='*48}")
    print(f" {title.center(46)} ")
    print(f"{'='*48}")
    print(f" AUROC:     {metrics['auroc']*100:6.2f}%")
    print(f" EER:       {metrics['eer']*100:6.2f}%")
    print(f" Accuracy:  {metrics['accuracy']*100:6.2f}%")
    print(f" F1-Score:  {metrics['f1']*100:6.2f}%")
    print(f" Precision: {metrics['precision']*100:6.2f}%")
    print(f" Recall:    {metrics['recall']*100:6.2f}%")
    print(f" Threshold: {metrics['threshold']:6.4f}")
    print(f"{'='*48}\n")
