"""Training script for Multimodal Audio-Visual NSG Detection.

Trains the Joint Multimodal Deep MMD detector with feature concatenation
or bidirectional cross-modal attention on FakeAVCeleb audio-visual pairs.
"""

import argparse
import os
import yaml
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.multimodal_dataset.fakeavceleb_dataset import FakeAVCelebDataset
from data.multimodal_dataset.multimodal_dataset import MultimodalDataset, PairedMultimodalDataset
from models.multimodal.joint_mmd import JointMultimodalMMDDetector
from utils.checkpoint import save_checkpoint
from utils.metrics import evaluate_detection, print_metrics_summary


def parse_args():
    parser = argparse.ArgumentParser(description="Train Multimodal Audio-Visual NSG Detector")
    parser.add_argument("--config", type=str, default="configs/multimodal.yaml")
    parser.add_argument("--fusion_type", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = {}
    if os.path.exists(args.config):
        with open(args.config, "r") as f:
            cfg = yaml.safe_load(f)

    fusion_type = args.fusion_type or cfg.get("fusion", {}).get("fusion_type", "cross_attention")
    epochs = args.epochs or cfg.get("training", {}).get("epochs", 20)
    lr = args.lr or cfg.get("training", {}).get("lr", 1e-4)
    batch_size = args.batch_size or cfg.get("dataset", {}).get("batch_size", 16)
    target_steps = cfg.get("temporal_alignment", {}).get("target_temporal_steps", 16)
    alignment_method = cfg.get("temporal_alignment", {}).get("alignment_method", "adaptive_pool")
    save_dir = f"experiments/{fusion_type}"
    ckpt_dir = cfg.get("training", {}).get("checkpoint_dir", "ckpts")

    device = torch.device(args.device)
    print(f"=== [Multimodal NSG-VD] Training with Fusion: '{fusion_type}' (Seed: {args.seed}, Device: {device}) ===")

    # 1. Datasets & Loaders
    raw_train = FakeAVCelebDataset(split="train", seed=args.seed)
    raw_val = FakeAVCelebDataset(split="val", seed=args.seed)

    train_dataset = MultimodalDataset(
        raw_train, target_temporal_steps=target_steps, alignment_method=alignment_method
    )
    val_dataset = MultimodalDataset(
        raw_val, target_temporal_steps=target_steps, alignment_method=alignment_method
    )

    paired_train = PairedMultimodalDataset(train_dataset)
    train_loader = DataLoader(paired_train, batch_size=batch_size, shuffle=True, drop_last=False)

    # 2. Model & Optimizer
    detector = JointMultimodalMMDDetector(
        video_dim=256,
        audio_dim=256,
        joint_dim=256,
        projection_dim=64,
        fusion_type=fusion_type,
        num_heads=4,
        num_layers=2,
        sigmas=[0.1, 0.5, 1.0, 2.0, 5.0],
        lambda_reg=0.01,
    ).to(device)

    optimizer = optim.AdamW(detector.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    best_mmd = -1.0

    # 3. Training Loop
    for epoch in range(1, epochs + 1):
        detector.train()
        total_loss = 0.0
        total_mmd = 0.0

        for r_v, r_a, f_v, f_a in train_loader:
            r_v, r_a = r_v.to(device), r_a.to(device)
            f_v, f_a = f_v.to(device), f_a.to(device)

            optimizer.zero_grad()
            loss, mmd_val, _ = detector(r_v, r_a, f_v, f_a)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_mmd += mmd_val.item()

        scheduler.step()
        avg_loss = total_loss / max(1, len(train_loader))
        avg_mmd = total_mmd / max(1, len(train_loader))

        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch [{epoch:03d}/{epochs:03d}] Loss: {avg_loss:.6f} | Multimodal MMD: {avg_mmd:.6f}")

        if avg_mmd > best_mmd:
            best_mmd = avg_mmd
            ckpt_filename = f"multimodal_{fusion_type}_best.pth"
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state_dict": detector.state_dict(),
                    "best_mmd": best_mmd,
                    "fusion_type": fusion_type,
                },
                save_dir=ckpt_dir,
                filename=ckpt_filename,
            )

    # 4. Initialize reference bank with real multimodal features
    detector.eval()
    real_v = torch.stack(
        [train_dataset[i][0] for i in range(len(train_dataset)) if int(train_dataset.base_dataset.samples[i]["binary_label"]) == 0]
    ).to(device)
    real_a = torch.stack(
        [train_dataset[i][1] for i in range(len(train_dataset)) if int(train_dataset.base_dataset.samples[i]["binary_label"]) == 0]
    ).to(device)

    detector.update_real_bank(real_v, real_a)

    # 5. Validation Evaluation
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    all_scores, all_labels = [], []
    with torch.no_grad():
        for v, a, bin_label, cat_idx, _ in val_loader:
            v, a = v.to(device), a.to(device)
            scores = detector.score_sample(v, a)
            all_scores.extend(scores.cpu().numpy().tolist())
            all_labels.extend(bin_label.numpy().tolist())

    metrics = evaluate_detection(np.array(all_labels), np.array(all_scores))
    print_metrics_summary(metrics, title=f"Multimodal Validation ({fusion_type})")

    # Save final model state with real bank
    final_path = os.path.join(save_dir, f"multimodal_{fusion_type}_seed{args.seed}_final.pth")
    ckpt_path = os.path.join(ckpt_dir, f"multimodal_{fusion_type}_best.pth")
    seed_ckpt_path = os.path.join(ckpt_dir, f"multimodal_{fusion_type}_seed{args.seed}_best.pth")
    save_dict = {
        "model_state_dict": detector.state_dict(),
        "real_bank": detector.deep_mmd.real_bank.cpu(),
        "threshold": metrics["threshold"],
        "metrics": metrics,
        "fusion_type": fusion_type,
        "seed": args.seed,
    }
    torch.save(save_dict, final_path)
    torch.save(save_dict, ckpt_path)
    torch.save(save_dict, seed_ckpt_path)
    print(f"[Multimodal NSG-VD] Saved final model with real bank to {ckpt_path} and {seed_ckpt_path}")


if __name__ == "__main__":
    main()
