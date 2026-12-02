"""Training script for Video Deep MMD (NSG-VD Visual Branch).

Optimizes the Deep MMD projection phi on video NSG features to maximize
the discrepancy between real reference videos and AI-generated videos.
"""

import argparse
import os
import yaml
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.feature_dataset.score_feature_dataset import PairedScoreFeatureDataset, ScoreFeatureDataset
from models.deep_mmd import DeepMMD
from utils.checkpoint import save_checkpoint
from utils.metrics import evaluate_detection, print_metrics_summary


def parse_args():
    parser = argparse.ArgumentParser(description="Train Video Deep MMD (NSG-VD)")
    parser.add_argument("--config", type=str, default="configs/video.yaml")
    parser.add_argument("--generation_model", type=str, default=None)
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

    gen_model = args.generation_model or cfg.get("data", {}).get("generation_model", "SEINE")
    epochs = args.epochs or cfg.get("training", {}).get("epochs", 20)
    lr = args.lr or cfg.get("training", {}).get("lr", 1e-4)
    batch_size = args.batch_size or cfg.get("data", {}).get("batch_size", 16)
    feature_dir = cfg.get("data", {}).get("feature_dir", "data/features/video")
    save_dir = cfg.get("training", {}).get("save_dir", "experiments/video_only")
    ckpt_dir = cfg.get("training", {}).get("checkpoint_dir", "ckpts")

    device = torch.device(args.device)
    print(f"=== [NSG-VD Video] Training on {gen_model} (Seed: {args.seed}, Device: {device}) ===")

    # 1. Dataset & DataLoader
    train_dataset = ScoreFeatureDataset(
        feature_dir=feature_dir,
        split="train",
        generation_model=gen_model,
    )
    val_dataset = ScoreFeatureDataset(
        feature_dir=feature_dir,
        split="val",
        generation_model=gen_model,
    )

    paired_train = PairedScoreFeatureDataset(train_dataset)
    train_loader = DataLoader(paired_train, batch_size=batch_size, shuffle=True, drop_last=False)

    # 2. Model & Optimizer
    model = DeepMMD(
        in_dim=256,
        hidden_dim=128,
        out_dim=64,
        sigmas=[0.1, 0.5, 1.0, 2.0, 5.0],
        lambda_reg=0.01,
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    best_mmd = -1.0

    # 3. Training Loop
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_mmd = 0.0

        for real_feat, fake_feat in train_loader:
            # Flatten or mean pool temporal frames if shape is (B, T, D)
            if real_feat.dim() == 3:
                real_feat = real_feat.mean(dim=1)
            if fake_feat.dim() == 3:
                fake_feat = fake_feat.mean(dim=1)

            real_feat = real_feat.to(device)
            fake_feat = fake_feat.to(device)

            optimizer.zero_grad()
            loss, mmd_val = model(real_feat, fake_feat)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_mmd += mmd_val.item()

        scheduler.step()
        avg_loss = total_loss / max(1, len(train_loader))
        avg_mmd = total_mmd / max(1, len(train_loader))

        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch [{epoch:03d}/{epochs:03d}] Loss: {avg_loss:.6f} | MMD(Real, Fake): {avg_mmd:.6f}")

        if avg_mmd > best_mmd:
            best_mmd = avg_mmd
            ckpt_path = os.path.join(ckpt_dir, f"standard-{gen_model}-mp.pth")
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_mmd": best_mmd,
                    "generation_model": gen_model,
                },
                save_dir=ckpt_dir,
                filename=f"standard-{gen_model}-mp.pth",
            )

    # 4. Initialize reference bank with real training features
    model.eval()
    real_features = torch.stack(
        [train_dataset[i][0].mean(dim=0) if train_dataset[i][0].dim() == 2 else train_dataset[i][0]
         for i in range(len(train_dataset)) if train_dataset.samples[i][1] == 0]
    ).to(device)
    model.update_real_bank(real_features)

    # 5. Validation Evaluation
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    all_scores, all_labels = [], []
    with torch.no_grad():
        for feat, label, sample_id in val_loader:
            if feat.dim() == 3:
                feat = feat.mean(dim=1)
            feat = feat.to(device)
            scores = model.score_sample(feat)
            all_scores.extend(scores.cpu().numpy().tolist())
            all_labels.extend(label.numpy().tolist())

    metrics = evaluate_detection(np.array(all_labels), np.array(all_scores))
    print_metrics_summary(metrics, title=f"NSG-VD Video Validation ({gen_model})")

    # Save final model state with real bank
    final_path = os.path.join(save_dir, f"video_mmd_seed{args.seed}_final.pth")
    ckpt_path = os.path.join(ckpt_dir, f"standard-{gen_model}-mp.pth")
    seed_ckpt_path = os.path.join(ckpt_dir, f"standard-{gen_model}_seed{args.seed}-mp.pth")
    save_dict = {
        "model_state_dict": model.state_dict(),
        "real_bank": model.real_bank.cpu(),
        "threshold": metrics["threshold"],
        "metrics": metrics,
        "generation_model": gen_model,
        "seed": args.seed,
    }
    torch.save(save_dict, final_path)
    torch.save(save_dict, ckpt_path)
    torch.save(save_dict, seed_ckpt_path)
    print(f"[NSG-VD Video] Saved final model with real bank to {ckpt_path} and {seed_ckpt_path}")


if __name__ == "__main__":
    main()
